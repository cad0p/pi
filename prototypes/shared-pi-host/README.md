# shared-pi-host — one pi process hosting several terminal windows

Throwaway spike from 2026-12-03, run against the pi 1.8.0 release. **Not production code, not for merge** — kept here for reference only.

The question: can N terminal windows share one long-lived pi runtime instead of running N full pi processes (about 242 MB RSS and 1.2 s of startup each with a heavy extension set)?

The answer this prototype measured: **technically yes** — pi 1.8's `InteractiveModeOptions.terminal` already accepts an injected `Terminal`, so a host process can run one `InteractiveMode` per window, each on its own `AgentSessionRuntime` with its own `ExtensionRunner`, and relay bytes to a thin raw-tty client over a unix socket. The host imported the live 1.8.0 dist read-only and hosted 3 interactive windows with the full extension set (footer, cost, context %, napkin status all rendering in every pane) in one process, spawning no child processes.

## Memory per extra window (the summary table)

| option | extra window | notes |
|---|---|---|
| today | ~197 MB post-GC fresh, ~242 MB typical, 450-550 MB after hours | full process each |
| host + relay (this prototype) | ~1-2 MB post-GC fresh and idle (measured) | plus one host of ~167 MB post-GC with the first window; thin client extra |
| client TUI + server-hosted sessions (RPC style) | 60-200 MB client estimate | client must load extensions for renderers, RPC mode stubs most extension UI |
| p3 server, one worker per session | 35 MiB with p3 plugins; ~200 MB with pi extensions | extensions not portable to the p3 plugin API as-is |
| shrink each process instead | today minus 75-110 MB in the best case | no architecture change |
| worker_threads, one per window | ~160 MB estimate | isolates do not share heap |

Measured host numbers (forced GC twice before each probe, rss/anon/heapUsed in MB):

| state | RSS | RssAnon | heapUsed | window ready |
|---|---|---|---|---|
| host, pi imported, no window | 141 | 89 | 32 | — |
| 1 window | 167 | 111 | 71 | 1575 ms |
| 2 windows | 167 | 111 | 71 | 686 ms |
| 3 windows | 169 | 113 | 75 | 665 ms |

So an extra fresh window costs about 1-2 MB instead of ~197 MB for a new pi process, and is ready in ~665-686 ms against 1575 ms for the first. Activation peaks are transient: 40-65 MB above the settled value until GC. The catch: the savings are real only for fresh or short windows — the shared part is the node+pi base and the extension module code, while long sessions grow to 450-550 MB each from per-session data (transcript entries of abandoned branches, uncollected garbage, allocator retention), none of which a daemon shares.

## Why this is not a product (the blockers)

- **Quit and signals**: `/quit`, Ctrl+D and extension `shutdown()` end in `process.exit(0)`, so closing one window kills all. `init()` installs process-wide SIGTERM/SIGHUP handlers per window and Ctrl+Z sends `process.kill(0, "SIGTSTP")`. Needs a host-callback patch on `InteractiveMode` — exactly what upstream #8747 proposed.
- **Process-global UI state**: keybindings, registered themes and the theme singleton are global, so windows cannot differ and a `/reload` in one window resets the others. Terminal capability negotiation (kitty protocol, colors, cell size) lives in `ProcessTerminal`; a relay terminal must negotiate on the client and forward it.
- **The real tty**: external editor, interactive `!` commands, image paste, stray `console.log` from pi or extensions all go to the host's stdout, not the window.
- **cwd and env**: the host has one `process.cwd()` and one `process.env`; extensions that read them (vault discovery, settings, todos) break across windows, and the bash tool spawns with the host's env — direnv, venvs, `SSH_AUTH_SOCK`, `TMUX` of the launching shell are lost. Only the bash tool can be fixed from outside (per-window env via `BashSpawnHook`); extension spawns cannot.
- **Extension closure state**: anything an extension keeps at module level is now shared across windows.
- **Crash and stall isolation**: one uncaught exception, OOM or synchronous stall (a big session JSON parse) freezes or kills every window. V8's heap limit is per process, so N long sessions reach it together.
- **Updates**: a pi update or extension change needs a host restart, ending all windows; in-flight turns are lost unless the host drains first.

Estimated effort at the time: ~2 person-weeks for an opt-in MVP (short-lived windows, alongside normal pi), 6-10 person-weeks plus ongoing upkeep for the robust version, including auditing ~25 extensions for process-global state.

## Upstream's stance

Upstream has declined this shape. On [#5700](https://github.com/earendil-works/pi/issues/5700) (multiple live sessions with TUI switching) badlogic replied: *"this is what pi server will be for. shoehorning this on the current architecture will not work, due to the way extensions need to be started and stopped"* — the "pi server" being the `apps/p2`/`apps/p3` direction in the monorepo, server plus one worker process per session, built on `packages/durable` (pi-durable). And [#8747](https://github.com/earendil-works/pi/issues/8747) — a host-safe `InteractiveSessionView` for daemon-backed terminals, from a similar external daemon project — was closed as not planned.

The conclusion of the write-up at the time: no-go on a robust daemon now — the memory win per window is large, but the blockers are engineering work across pi core and every extension, crashes and stalls couple across windows, and it means carrying a local `InteractiveMode` patch against a weekly upstream that has declined this shape. Spend the effort on per-process memory first; revisit if upstream's pi server lands with an extension compatibility story. A 2-week opt-in MVP would be a reasonable experiment only if memory pressure becomes a real pain.

## Files

- `host.mjs` — the host: imports the live 1.8.0 dist read-only, `SocketTerminal` implementing pi-tui's `Terminal`, one shared `ModelRuntime` across windows, in-memory sessions, SIGUSR2 memory probe with forced GC
- `client.mjs` — the thin client: raw-tty relay, stdin to socket, socket to stdout, resize messages
- `run.sh` — the measurement harness: tmux on a private socket, all under `unshare -rn` and a measurement flock, SIGKILL at the end
- `host.log`, `run1.out` — the measured run's logs
- `pane-w1.txt` … `pane-w3.txt` — captured pane content proving each window rendered the normal interactive footer

Caveats if you re-run this: paths are hardcoded to one machine (`/home/pier`, a specific node and pi install), sessions were fresh in-memory and idle and never prompted (no network in the netns), so the probe measures the shared base, not per-session growth; the thin client's own RSS was never measured. Also: a tmux server started under `flock` inherits the lock fd and keeps the lock after the script dies — `run.sh` kills its tmux server in an EXIT/TERM trap for exactly that reason.
