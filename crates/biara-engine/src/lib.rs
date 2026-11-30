//! Durable recovery jobs with private QEMU/LLVM worker processes.
//!
//! The coordinator owns canonical CFG updates and commits versioned SQLite WAL
//! artifacts. Long-lived workers map immutable image snapshots and keep private
//! QEMU state and LLVM contexts. Translation failures remain guest-analysis
//! facts, and so does a block whose translation alone kills its worker (QEMU
//! asserts on some invalid encodings); IPC and storage failures abort rather
//! than masquerade as them.
//!
//! Cache identity binds binary bytes, libtcg bytes, CPU model, executable
//! implementation and the pinned analysis triple (`biara_proto::ANALYSIS_TRIPLE`).
//! Recovery variants additionally bind entry sets and limits,
//! never the worker count. Resolution keys contain the relevant function body
//! and callee facts, invalidating jobs when recovery changes their dependencies.
//! Block jobs commit as responses arrive; graph checkpoints are throttled (to a
//! multiple of their own cost, as each writes the whole manifest) and
//! resolver checkpoints retain dependency rounds. Interrupted frontiers are
//! rebuilt from committed graph/translation artifacts, not serialized threads.
//! Translation workers take small leases and accept another as soon as they
//! finish. Resolution jobs also refill idle workers without fixed-batch barriers;
//! their complete call summaries (including memory and named-register returns)
//! merge in entry order, irrespective of completion or cache hits.
//! Resolver wire buffers are released before building LLVM IR. At job boundaries,
//! GNU/Linux workers return large amounts of freed arena memory to the OS rather
//! than retaining each worker's largest resolver allocation until process exit.
//! `Options::memory_budget` partitions one Unix address-space budget across the
//! coordinator and its worker pool: the coordinator keeps half and each worker
//! is spawned under an inherited `RLIMIT_AS` of `remaining/workers`, so the sum
//! of hard caps never exceeds the budget (parents only lower inherited caps).
//! macOS refuses `RLIMIT_AS`; there each process watches its own footprint
//! against the cap instead ([`limit_memory`]).
//! `Session::set_progress` installs an optional durable-checkpoint observer;
//! `Session::pool_size` reports the actual spawned worker count for supervision.
//!
//! Schema 2 checkpoints reference project-bound immutable block artifacts.
//! Strong Arc identities skip serialization/hashing of unchanged IR, including
//! after restoration. Copy-on-write edits and re-cuts publish new identities.
//! Artifact inserts, manifest heads, resolver state and candidate progress commit
//! in one transaction; failed publication leaves both disk and version cache old.
//! Progress can advance beyond the resolver checkpoint, but restoration pairs
//! resolver graphs with their own dependency state. Finished requests use the
//! final graph, even when the last resolver checkpoint predates a budget limit.
//! Restoration reads artifacts in bounded batches and verifies/decodes them
//! across the worker budget; any mismatch aborts the restore.
//! Schema 1 migration keeps historical jobs/candidates and retires obsolete graph
//! payloads; cache reuse still requires the same executable implementation.
//!
//! Default storage is `$XDG_CACHE_HOME/biara/<binary-hash>/analysis.sqlite`
//! (or `$HOME/.cache`); an explicit database can hold multiple images. Discovery
//! candidates and partial recovery are distinct from finished analysis requests.
mod checkpoint;
mod memory;
mod store;
mod worker;
use biara_lift::{RecoverySnapshot, RecoveryState, ResolutionArtifact};
use biara_tcg::{Block, ContextInfo, IrCodec, Libtcg, TranslationRequest, Translator};
pub use memory::{
    inherit_memory_limit, limit_child_memory, limit_memory, limit_memory_range, raise_memory_limit,
};
use parking_lot::Mutex;
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};
pub use worker::worker;
use worker::{Config, GuestError, Pool, Request, Response, Translation};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Database(#[from] rusqlite::Error),
    #[error(transparent)]
    Wire(#[from] postcard::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Tcg(#[from] biara_tcg::Error),
    #[error(transparent)]
    Loader(#[from] biara_loader::Error),
    #[error(transparent)]
    Lift(#[from] biara_lift::Error),
    #[error("analysis engine: {0}")]
    Engine(String),
}
pub struct Options {
    pub binary: PathBuf,
    pub libtcg: PathBuf,
    pub cpu: Option<String>,
    pub database: Option<PathBuf>,
    pub workers: usize,
    /// Total Unix address-space budget for coordinator plus worker pool.
    /// The coordinator keeps half; workers split the remaining half. Minimum
    /// 2 GiB so each side has at least 1 GiB for native mappings and analysis.
    pub memory_budget: u64,
    pub executable: PathBuf,
}
/// Durable-checkpoint observer: invoked after every committed checkpoint and
/// at finish; failures abort recovery (resumable) rather than publishing
/// partial graphs.
pub type ProgressObserver = Box<dyn FnMut(&biara_cfg::Cfg) -> Result<(), Error> + Send>;
pub struct Session {
    options: Options,
    store: store::Store,
    library: Arc<Mutex<Libtcg>>,
    info: ContextInfo,
    codec: IrCodec,
    pool: Option<Pool>,
    cached: BTreeMap<String, Vec<u8>>,
    versions: checkpoint::Versions,
    progress: Option<ProgressObserver>,
    last_checkpoint: Instant,
    /// Least time between progress checkpoints: a multiple of the last one's
    /// cost, as each writes the whole graph manifest.
    checkpoint_interval: Duration,
    translated: usize,
    reused: usize,
    resolved: usize,
    reused_resolutions: usize,
    /// Translations whose worker exited: not sent to a worker again this session.
    crashed_translations: BTreeSet<String>,
    /// Functions whose resolution worker exited this session: not tried
    /// again, as a later round's graph for them is only larger.
    failed_resolutions: BTreeSet<u64>,
    /// Functions whose resolution needed a worker on its own: later rounds
    /// send them there at once, not first to a pooled worker to run out.
    large_resolutions: BTreeSet<u64>,
}
impl Session {
    pub fn open(
        mut options: Options,
        entries: &[u64],
        resolve: &biara_lift::ResolveOptions,
    ) -> Result<Self, Error> {
        if options.workers == 0 {
            return Err(Error::Engine("worker budget must be nonzero".into()));
        }
        // Half/half partition: coordinator keeps memory_budget/2 and each worker
        // inherits remaining/workers. Every side needs at least MIN_WORKER_BYTES
        // of address space (mapped LLVM + libtcg JIT reservation), so the total
        // minimum is MIN_MEMORY_BYTES.
        if options.memory_budget < biara_proto::MIN_MEMORY_BYTES {
            return Err(Error::Engine(
                "memory budget must be at least 2 GiB for coordinator plus worker".into(),
            ));
        }
        let per_worker = options.memory_budget / 2 / options.workers as u64;
        if per_worker < biara_proto::MIN_WORKER_BYTES {
            let clamped = (options.memory_budget / 2 / biara_proto::MIN_WORKER_BYTES) as usize;
            options.workers = clamped.max(1);
        }
        options.binary = options.binary.canonicalize()?;
        options.libtcg = options.libtcg.canonicalize()?;
        let variant = postcard::to_stdvec(&(
            biara_lift::RECOVERY_STATE_VERSION,
            entries,
            resolve.cfg.os,
            resolve.cfg.max_blocks,
            resolve.max_rounds,
            resolve.max_table_entries,
            // The callback limits change what a stored analysis resolved to, so
            // they belong in the variant key. Without them a database finished
            // under one pair is restored and returned for a run with another.
            resolve.callback_depth_limit,
            resolve.callback_state_limit,
            &resolve.cfg.jump_tables,
            &resolve.cfg.incomplete_jump_tables,
            &resolve.cfg.indirect_calls,
            &resolve.cfg.imports,
            resolve
                .cfg
                .discovery
                .as_ref()
                .map(|d| (&d.code, &d.extents, &d.data_pointers)),
            &resolve.cfg.function_starts,
        ))?;
        let mut store = store::Store::open(&options, &variant)?;
        store.seed(entries)?;
        let library = Libtcg::load(&options.libtcg, options.cpu.as_deref())?;
        let (info, codec) = {
            let library = library.lock();
            (library.info().clone(), library.codec())
        };
        eprintln!(
            "analysis: {} candidate entries; persistent recovery enabled",
            entries.len()
        );
        Ok(Self {
            options,
            store,
            library,
            info,
            codec,
            pool: None,
            cached: BTreeMap::new(),
            versions: checkpoint::Versions::default(),
            progress: None,
            last_checkpoint: Instant::now()
                .checked_sub(Duration::from_secs(2))
                .unwrap_or_else(Instant::now),
            checkpoint_interval: MIN_CHECKPOINT_INTERVAL,
            translated: 0,
            reused: 0,
            resolved: 0,
            reused_resolutions: 0,
            crashed_translations: BTreeSet::new(),
            failed_resolutions: BTreeSet::new(),
            large_resolutions: BTreeSet::new(),
        })
    }
    pub fn lib(&self) -> Arc<Mutex<Libtcg>> {
        self.library.clone()
    }
    /// Total address-space budget shared by coordinator and worker pool.
    pub fn memory_budget(&self) -> u64 {
        self.options.memory_budget
    }
    /// Coordinator half of the budget. The supervisor sets soft=hard=half on
    /// the service process; `Session::open` never lowers an inherited ceiling
    /// (Unix caps are only reducible by descendants), so workers spawned below
    /// each inherit at most this half and divide it further.
    pub fn coordinator_budget(&self) -> u64 {
        self.options.memory_budget / 2
    }
    /// Per-worker address-space share of the remaining half. Each spawned
    /// worker inherits at most this cap via `Pool` pre-exec; the sum of worker
    /// hard caps plus the coordinator half never exceeds the total budget.
    pub fn worker_budget(&self) -> u64 {
        self.options.memory_budget / 2 / self.options.workers.max(1) as u64
    }
    /// Actual spawned worker count (clamped at open so each share holds room).
    /// Supervisors use this, not the requested count, for hard partitioning.
    pub fn pool_size(&self) -> usize {
        self.pool
            .as_ref()
            .map_or(self.options.workers, |pool| pool.len())
    }
    /// Optional durable-checkpoint observer. Invoked after every committed
    /// checkpoint and at finish; failures abort recovery (resumable) rather
    /// than publishing partial graphs. Receives the committed `Cfg` by
    /// reference: emit deltas without copying the full graph.
    pub fn set_progress(&mut self, observer: ProgressObserver) {
        self.progress = Some(observer);
    }
    fn worker_config(&self) -> Config {
        Config {
            binary: self.store.snapshot.clone(),
            library: self.options.libtcg.clone(),
            cpu: self.options.cpu.clone(),
            binary_hash: self.store.binary_hash.clone(),
            library_hash: self.store.library_hash.clone(),
            parent: std::process::id(),
        }
    }
    fn pool(&mut self) -> Result<&mut Pool, Error> {
        if self.pool.is_none() {
            self.pool = Some(Pool::new(
                &self.options.executable,
                &self.worker_config(),
                self.options.workers,
                self.worker_budget(),
            )?);
        }
        Ok(self.pool.as_mut().expect("initialized worker pool"))
    }
    fn translation_key(&self, request: &TranslationRequest<'_>) -> Result<String, Error> {
        Ok(store::key(&postcard::to_stdvec(&(
            &self.store.project,
            "translate",
            request.pc,
            request.code_base,
            request.code.len(),
            request.max_insns,
        ))?))
    }
    fn prefetch_inner(&mut self, requests: &[TranslationRequest<'_>]) -> Result<(), Error> {
        // Bounded batches keep unscheduled work and decoded IR out of memory.
        for batch in requests.chunks(64) {
            let mut misses = Vec::new();
            let mut seen = BTreeSet::new();
            for request in batch {
                let key = self.translation_key(request)?;
                if !seen.insert(key.clone()) || self.cached.contains_key(&key) {
                    continue;
                }
                if self.crashed_translations.contains(&key) {
                    self.remember_crash(key, request.pc)?;
                } else if let Some(bytes) = self.store.get(&key)? {
                    self.reused += 1;
                    self.remember(key, bytes);
                } else {
                    misses.push((
                        key,
                        Translation {
                            pc: request.pc,
                            base: request.code_base,
                            length: request.code.len(),
                            max_insns: request.max_insns,
                        },
                    ));
                }
            }
            if misses.is_empty() {
                continue;
            }
            let count = self.options.workers.min(misses.len());
            // Small leases keep an expensive block from trapping a worker's
            // remaining queue; completed workers immediately take another lease.
            let grain = misses.len().div_ceil(count).clamp(1, 4);
            let mut leases: VecDeque<Vec<usize>> = (0..misses.len())
                .collect::<Vec<_>>()
                .chunks(grain)
                .map(<[usize]>::to_vec)
                .collect();
            let mut in_flight = vec![None; count];
            let mut active = 0;
            for (index, assigned) in in_flight.iter_mut().enumerate() {
                let Some(lease) = leases.pop_front() else {
                    break;
                };
                self.pool()?
                    .send(index, &translate_request(&misses, &lease))?;
                *assigned = Some(lease);
                active += 1;
            }
            while active != 0 {
                // Same abort-not-fact contract as resolution: IPC/DB errors
                // propagate with durable checkpoints intact.
                let (index, response) = self.pool()?.receive()?;
                let lease = in_flight
                    .get_mut(index)
                    .and_then(Option::take)
                    .ok_or_else(|| Error::Engine("unexpected worker response index".into()))?;
                match response {
                    Some(Response::Translate(results)) => {
                        if results.len() != lease.len() {
                            return Err(Error::Engine("translation response count differs".into()));
                        }
                        let encoded = lease
                            .iter()
                            .zip(results)
                            .map(|(&request, result)| {
                                Ok((misses[request].0.as_str(), postcard::to_stdvec(&result)?))
                            })
                            .collect::<Result<Vec<_>, Error>>()?;
                        // Durability follows completion, independently of lease order.
                        self.store.put(
                            "translate",
                            encoded.iter().map(|(key, bytes)| (*key, bytes.as_slice())),
                        )?;
                        for (key, bytes) in encoded {
                            self.translated += 1;
                            self.remember(key.to_owned(), bytes);
                        }
                    }
                    // The lifter crashed on one of the lease's blocks (QEMU
                    // asserts on some invalid encodings): retry them one by
                    // one, so only the block that crashes it is lost.
                    None if lease.len() > 1 => {
                        self.pool()?.respawn(index)?;
                        leases.extend(lease.iter().map(|&request| vec![request]));
                    }
                    // That block is untranslatable for this session. Nothing
                    // is stored for it, so a later run (or lifter) tries again.
                    None => {
                        self.pool()?.respawn(index)?;
                        let (key, request) = &misses[lease[0]];
                        eprintln!(
                            "analysis: the lifter crashed translating {:#x}; it stays untranslated",
                            request.pc
                        );
                        self.crashed_translations.insert(key.clone());
                        self.remember_crash(key.clone(), request.pc)?;
                    }
                    Some(_) => return Err(Error::Engine("unexpected translation response".into())),
                }
                if let Some(lease) = leases.pop_front() {
                    self.pool()?
                        .send(index, &translate_request(&misses, &lease))?;
                    in_flight[index] = Some(lease);
                } else {
                    active -= 1;
                }
            }
        }
        Ok(())
    }
    fn remember_crash(&mut self, key: String, pc: u64) -> Result<(), Error> {
        let result: Result<Vec<u8>, GuestError> = Err(GuestError::Crashed(pc));
        self.remember(key, postcard::to_stdvec(&result)?);
        Ok(())
    }
    fn remember(&mut self, key: String, bytes: Vec<u8>) {
        // Cap transient decoded wire bytes: ~32 MiB or 128 entries, whichever is
        // smaller, so libcrypto-scale frontiers cannot retain unbounded IR.
        const MAX_ENTRIES: usize = 128;
        const MAX_BYTES: usize = 32 * 1024 * 1024;
        let mut retained: usize = self.cached.values().map(Vec::len).sum();
        while !self.cached.is_empty()
            && (self.cached.len() >= MAX_ENTRIES || retained + bytes.len() > MAX_BYTES)
        {
            if let Some((_, evicted)) = self.cached.pop_first() {
                retained = retained.saturating_sub(evicted.len());
            } else {
                break;
            }
        }
        self.cached.insert(key, bytes);
    }
    pub fn finish(&mut self, cfg: &biara_cfg::Cfg) -> Result<(), Error> {
        self.save_checkpoint(cfg, None, true)?;
        eprintln!(
            "analysis: {} functions, {} blocks; {} new / {} cached translations; {} new / {} cached resolution jobs; {} limitations",
            cfg.functions.len(),
            cfg.blocks.len(),
            self.translated,
            self.reused,
            self.resolved,
            self.reused_resolutions,
            cfg.issues().count()
        );
        Ok(())
    }
    /// Delete rebuildable per-block job cache rows, keeping durable CFG
    /// artifacts. Returns deleted row count; resume re-translates as needed.
    pub fn prune_rebuildable_cache(&mut self) -> Result<usize, Error> {
        self.store.prune_rebuildable_cache()
    }
    fn save_checkpoint(
        &mut self,
        cfg: &biara_cfg::Cfg,
        state: Option<&RecoveryState>,
        finished: bool,
    ) -> Result<(), Error> {
        let prepared = self
            .versions
            .prepare(cfg, &self.codec, &self.store.project)?;
        let resolver = state.map(postcard::to_stdvec).transpose()?;
        self.store
            .checkpoint(cfg, &prepared, resolver.as_deref(), finished)?;
        self.versions.commit(cfg, prepared);
        if let Some(observer) = self.progress.as_mut() {
            observer(cfg)?;
        }
        Ok(())
    }
    fn resolve_inner(
        &mut self,
        cfg: &biara_cfg::Cfg,
        pending: &BTreeSet<u64>,
        max_entries: u64,
    ) -> Result<ResolutionArtifact, Error> {
        let mut combined = ResolutionArtifact {
            targets: BTreeMap::new(),
            calls: Default::default(),
        };
        let count = self.options.workers.min(pending.len());
        let mut entries = pending.iter().copied();
        let mut results = BTreeMap::new();
        let mut in_flight = Vec::with_capacity(count);
        let mut active = 0;
        // Jobs whose worker exited, or that needed a worker alone before: run
        // alone, with every worker's share.
        let mut alone = Vec::new();
        for index in 0..count {
            let job = self.fill_resolution_slot(
                index,
                &mut entries,
                cfg,
                max_entries,
                &mut results,
                &mut alone,
            )?;
            active += usize::from(job.is_some());
            in_flight.push(job);
        }
        while active != 0 {
            // IPC/storage failures abort here with prior checkpoints intact
            // (resumable); they never become TranslationFailure facts or a
            // published finished graph. A worker that exits loses only its job.
            let (index, response) = self.pool()?.receive()?;
            let (entry, key, view) = in_flight
                .get_mut(index)
                .and_then(Option::take)
                .ok_or_else(|| Error::Engine("unexpected resolution index".into()))?;
            match response {
                Some(Response::Resolve(artifact)) => {
                    let bytes = postcard::to_stdvec(&artifact)?;
                    self.store
                        .put("resolve", [(key.as_str(), bytes.as_slice())])?;
                    self.resolved += 1;
                    results.insert(entry, artifact);
                }
                // Most likely a function too large for one worker's share.
                None => {
                    self.pool()?.respawn(index)?;
                    alone.push((entry, key, view));
                }
                Some(_) => return Err(Error::Engine("unexpected resolution response".into())),
            }
            let job = self.fill_resolution_slot(
                index,
                &mut entries,
                cfg,
                max_entries,
                &mut results,
                &mut alone,
            )?;
            if job.is_none() {
                active -= 1;
            }
            in_flight[index] = job;
        }
        self.resolve_alone(alone, max_entries, &mut results)?;
        // Commit completion-order artifacts, but merge facts in entry order.
        for (_, artifact) in results {
            merge(&mut combined, artifact);
        }
        combined
            .calls
            .sites
            .sort_by_key(|site| (site.caller, site.pc));
        Ok(combined)
    }
    fn fill_resolution_slot(
        &mut self,
        index: usize,
        entries: &mut impl Iterator<Item = u64>,
        cfg: &biara_cfg::Cfg,
        max_entries: u64,
        results: &mut BTreeMap<u64, ResolutionArtifact>,
        alone: &mut Vec<(u64, String, Vec<u8>)>,
    ) -> Result<Option<(u64, String, Vec<u8>)>, Error> {
        for entry in entries {
            let selected = BTreeSet::from([entry]);
            let view = biara_lift::resolution_view(cfg, &selected);
            let bytes = view.encode(&self.codec)?;
            let key = store::key(&postcard::to_stdvec(&(
                &self.store.project,
                "resolve",
                max_entries,
                &bytes,
            ))?);
            if let Some(result) = self.store.get(&key)? {
                results.insert(entry, postcard::from_bytes(&result)?);
                self.reused_resolutions += 1;
            } else if self.failed_resolutions.contains(&entry) {
                results.insert(
                    entry,
                    ResolutionArtifact {
                        targets: BTreeMap::new(),
                        calls: Default::default(),
                    },
                );
            } else if self.large_resolutions.contains(&entry) {
                alone.push((entry, key, bytes));
            } else {
                self.pool()?.send(
                    index,
                    &Request::Resolve {
                        cfg: bytes.clone(),
                        entries: selected,
                        max_entries,
                    },
                )?;
                return Ok(Some((entry, key, bytes)));
            }
        }
        Ok(None)
    }
    /// Run resolution jobs whose pooled worker exited one at a time on a
    /// single worker holding the whole worker half of the budget: the pool is
    /// stopped meanwhile, so the budget still holds. A job that fails even
    /// then leaves its function's indirect targets unresolved (limitations of
    /// the graph already) and is not tried again this session. Nothing is
    /// stored for it, so a run with more memory tries it again.
    fn resolve_alone(
        &mut self,
        jobs: Vec<(u64, String, Vec<u8>)>,
        max_entries: u64,
        results: &mut BTreeMap<u64, ResolutionArtifact>,
    ) -> Result<(), Error> {
        if jobs.is_empty() {
            return Ok(());
        }
        let budget = self.options.memory_budget / 2;
        let mut solo = None;
        if self.options.workers > 1 {
            self.pool = None;
            solo = Some(Pool::new(
                &self.options.executable,
                &self.worker_config(),
                1,
                budget,
            )?);
        }
        for (entry, key, view) in jobs {
            let response = match solo.as_mut() {
                Some(solo) => {
                    if self.large_resolutions.insert(entry) {
                        eprintln!(
                            "analysis: the worker resolving {entry:#x} exited; retrying it alone with {} MiB",
                            budget >> 20
                        );
                    }
                    solo.send(
                        0,
                        &Request::Resolve {
                            cfg: view,
                            entries: BTreeSet::from([entry]),
                            max_entries,
                        },
                    )?;
                    let (_, response) = solo.receive()?;
                    if response.is_none() {
                        solo.respawn(0)?;
                    }
                    response
                }
                None => None,
            };
            match response {
                Some(Response::Resolve(artifact)) => {
                    let bytes = postcard::to_stdvec(&artifact)?;
                    self.store
                        .put("resolve", [(key.as_str(), bytes.as_slice())])?;
                    self.resolved += 1;
                    results.insert(entry, artifact);
                }
                None => {
                    eprintln!(
                        "analysis: the worker resolving {entry:#x} exited (out of memory or a crash); \
                         its indirect targets stay unresolved"
                    );
                    self.failed_resolutions.insert(entry);
                    results.insert(
                        entry,
                        ResolutionArtifact {
                            targets: BTreeMap::new(),
                            calls: Default::default(),
                        },
                    );
                }
                Some(_) => return Err(Error::Engine("unexpected resolution response".into())),
            }
        }
        Ok(())
    }
}
/// Copy a consistent, portable snapshot of the job database to `destination`.
/// Uses SQLite `VACUUM INTO` over a read connection, so the export contains a
/// checkpointed, host-path-free copy (WAL merged, image snapshot referenced by
/// content hash under `biara-images/`, resume-safe) even while the live
/// database keeps its WAL. Parent compresses/uploads the snapshot for jobs.
pub fn export_database(
    source: &std::path::Path,
    destination: &std::path::Path,
) -> Result<(), Error> {
    let db = rusqlite::Connection::open(source)?;
    db.busy_timeout(std::time::Duration::from_secs(30))?;
    db.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);")?;
    let escaped: String = destination
        .as_os_str()
        .to_string_lossy()
        .replace('\'', "''");
    db.execute_batch(&format!("VACUUM INTO '{escaped}';"))?;
    Ok(())
}
fn translate_request(misses: &[(String, Translation)], lease: &[usize]) -> Request {
    Request::Translate(
        lease
            .iter()
            .map(|&request| misses[request].1.clone())
            .collect(),
    )
}
fn merge(destination: &mut ResolutionArtifact, source: ResolutionArtifact) {
    for (pc, result) in source.targets {
        match destination.targets.entry(pc) {
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(result);
            }
            std::collections::btree_map::Entry::Occupied(mut entry) => {
                let old = entry.get_mut();
                old.targets.extend(result.targets);
                old.complete &= result.complete;
                old.limited |= result.limited;
            }
        }
    }
    destination.calls.merge(source.calls);
}
impl Translator for Session {
    fn info(&self) -> &ContextInfo {
        &self.info
    }
    fn prefetch(&mut self, requests: &[TranslationRequest<'_>]) -> Result<(), biara_tcg::Error> {
        self.prefetch_inner(requests)
            .map_err(|e| biara_tcg::Error::Backend(e.to_string()))
    }
    fn translate(
        &mut self,
        code: &[u8],
        code_base: u64,
        pc: u64,
        max_insns: u32,
    ) -> Result<Block, biara_tcg::Error> {
        let request = TranslationRequest {
            code,
            code_base,
            pc,
            max_insns,
        };
        let key = self
            .translation_key(&request)
            .map_err(|e| biara_tcg::Error::Backend(e.to_string()))?;
        self.prefetch(std::slice::from_ref(&request))?;
        let bytes = self
            .cached
            .remove(&key)
            .ok_or_else(|| biara_tcg::Error::Backend("translated block missing".into()))?;
        let result: Result<Vec<u8>, GuestError> =
            postcard::from_bytes(&bytes).map_err(|e| biara_tcg::Error::Codec(e.to_string()))?;
        match result {
            Ok(bytes) => self.codec.decode(&bytes),
            Err(error) => Err(error.into_error()),
        }
    }
}
/// Progress checkpoints write the whole graph manifest (hundreds of MiB for
/// millions of blocks): spacing them by this multiple of their cost keeps
/// them under a fifth of the recovery time.
const CHECKPOINT_COST_FACTOR: u32 = 4;
const MIN_CHECKPOINT_INTERVAL: Duration = Duration::from_secs(2);
impl biara_cfg::RecoveryBackend for Session {
    fn checkpoint_cfg(&mut self, cfg: &biara_cfg::Cfg) -> Result<(), biara_cfg::Error> {
        if self.last_checkpoint.elapsed() < self.checkpoint_interval {
            return Ok(());
        }
        let result = (|| -> Result<(), Error> {
            let start = Instant::now();
            self.save_checkpoint(cfg, None, false)?;
            self.last_checkpoint = Instant::now();
            self.checkpoint_interval =
                (start.elapsed() * CHECKPOINT_COST_FACTOR).max(MIN_CHECKPOINT_INTERVAL);
            eprintln!(
                "analysis: recovering {} candidates; {} committed blocks",
                cfg.functions.len(),
                cfg.blocks.len()
            );
            Ok(())
        })();
        result.map_err(|error| biara_cfg::Error::Backend(error.to_string()))
    }
}
impl biara_lift::RecoveryBackend for Session {
    fn restore(&mut self) -> Result<Option<RecoverySnapshot>, biara_lift::Error> {
        let store::StoredRecovery {
            graph,
            resolver_graph,
            resolver_state,
            resolver_state_codec,
            finished,
        } = self
            .store
            .state()
            .map_err(|e| biara_lift::Error::Llvm(e.to_string()))?;
        let (manifest, state) = if finished {
            eprintln!("analysis: reusing completed recovery snapshot");
            (graph, RecoveryState::default())
        } else if let Some(manifest) = resolver_graph {
            let bytes = resolver_state.ok_or_else(|| {
                biara_lift::Error::Llvm(
                    "resolver checkpoint is missing its dependency state".into(),
                )
            })?;
            let bytes = store::decode_blob(resolver_state_codec, &bytes)
                .map_err(|e| biara_lift::Error::Llvm(e.to_string()))?;
            (
                Some(manifest),
                postcard::from_bytes(&bytes).map_err(|e| biara_lift::Error::Llvm(e.to_string()))?,
            )
        } else {
            if resolver_state.is_some() {
                return Err(biara_lift::Error::Llvm(
                    "dependency state has no resolver graph".into(),
                ));
            }
            (graph, RecoveryState::default())
        };
        let Some(bytes) = manifest else {
            if finished {
                return Err(biara_lift::Error::Llvm(
                    "finished recovery has no graph manifest".into(),
                ));
            }
            return Ok(None);
        };
        let project = &self.store.project;
        let backend = |e: Error| biara_tcg::Error::Backend(e.to_string());
        let (cfg, ids) = biara_cfg::Cfg::decode_manifest(
            &bytes,
            &self.codec,
            self.options.workers,
            |id| self.store.block_bytes(id).map_err(backend),
            |id, bytes| store::verify_block(project, id, bytes).map_err(backend),
        )?;
        self.versions.restore(&cfg, ids);
        Ok(Some(RecoverySnapshot {
            cfg,
            state,
            finished,
        }))
    }
    fn checkpoint(
        &mut self,
        cfg: &biara_cfg::Cfg,
        state: &RecoveryState,
    ) -> Result<(), biara_lift::Error> {
        self.save_checkpoint(cfg, Some(state), false)
            .map_err(|e| biara_lift::Error::Llvm(e.to_string()))
    }
    fn resolve(
        &mut self,
        cfg: &biara_cfg::Cfg,
        pending: &BTreeSet<u64>,
        _machine: &biara_ir_compat::targets::TargetMachine,
        _read: &dyn Fn(u64, &mut [u8]) -> bool,
        max_entries: u64,
    ) -> Result<ResolutionArtifact, biara_lift::Error> {
        self.resolve_inner(cfg, pending, max_entries)
            .map_err(|e| biara_lift::Error::Llvm(e.to_string()))
    }
}
