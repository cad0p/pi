// Throwaway spike: one node process hosting N interactive pi windows (InteractiveMode + full extensions),
// each attached over a unix socket by a thin raw-tty client (client.mjs). Not production code.
// usage: node --expose-gc host.mjs <socketPath> [logFile]
import net from "node:net";
import fs from "node:fs";
const PKG = "/home/pier/.pi/agent/install/releases/1.8.0/node_modules/@earendil-works/pi-coding-agent/dist";
const pi = await import(`${PKG}/index.js`);
const { getAgentDir } = await import(`${PKG}/config.js`);
const { initTheme } = await import(`${PKG}/modes/interactive/theme/theme.js`);
const trust = await import(`${PKG}/core/trust-manager.js`);
const sockPath = process.argv[2];
const logFile = process.argv[3] ?? "/data/tmp/pidaemon/host.log";
const log = (...a) => fs.appendFileSync(logFile, `${new Date().toISOString()} ${a.join(" ")}\n`);
const agentDir = getAgentDir();
const trustStore = new trust.ProjectTrustStore(agentDir);
let sharedModelRuntime; // share one ModelRuntime (auth + model catalog) across windows
let themeInited = false;
const mem = () => { const s = fs.readFileSync("/proc/self/status", "utf8"); const g = (k) => Math.round(+s.match(new RegExp(`${k}:\\s+(\\d+)`))[1] / 1024); const m = process.memoryUsage(); return `rss=${g("VmRSS")} anon=${g("RssAnon")} heapUsed=${m.heapUsed >> 20}`; };
log("host up", mem());

// Terminal backed by a socket. Everything pi-tui writes goes to the client; client bytes are input.
class SocketTerminal {
	constructor(sock, cols, rows) { this.sock = sock; this.cols = cols; this.rws = rows; }
	start(onInput, onResize) { this.onInput = onInput; this.onResize = onResize; }
	stop() {}
	async drainInput() {}
	write(d) { if (!this.sock.destroyed) this.sock.write(d); }
	get columns() { return this.cols; }
	get rows() { return this.rws; }
	get kittyProtocolActive() { return false; }
	get modifyOtherKeysActive() { return false; }
	moveBy(n) { if (n > 0) this.write(`\x1b[${n}B`); else if (n < 0) this.write(`\x1b[${-n}A`); }
	hideCursor() { this.write("\x1b[?25l"); }
	showCursor() { this.write("\x1b[?25h"); }
	clearLine() { this.write("\x1b[K"); }
	clearFromCursor() { this.write("\x1b[J"); }
	clearScreen() { this.write("\x1b[2J\x1b[H"); }
	setTitle(t) { this.write(`\x1b]0;${t}\x07`); }
	setProgress() {}
	setProgramStatus() {}
	resize(c, r) { this.cols = c; this.rws = r; this.onResize?.(); }
}
const term = (sock, c, r) => new Proxy(new SocketTerminal(sock, c, r), { get(t, k) { if (k in t) return typeof t[k] === "function" ? t[k].bind(t) : t[k]; return () => {}; } });

async function openWindow(sock, hello) {
	const t0 = Date.now();
	const cwd = hello.cwd;
	const createRuntime = async ({ cwd, agentDir, sessionManager, sessionStartEvent }) => {
		const projectTrusted = trustStore.get(cwd) ?? !trust.hasTrustRequiringProjectResources(cwd);
		const settingsManager = pi.SettingsManager.create(cwd, agentDir, { projectTrusted });
		const services = await pi.createAgentSessionServices({ cwd, agentDir, settingsManager, modelRuntime: sharedModelRuntime, modelRuntimeSignal: AbortSignal.timeout(15_000) });
		sharedModelRuntime ??= services.modelRuntime;
		const created = await pi.createAgentSessionFromServices({ services, sessionManager, sessionStartEvent });
		return { ...created, services, diagnostics: services.diagnostics };
	};
	const sessionManager = hello.session ? pi.SessionManager.open(hello.session, undefined, cwd) : pi.SessionManager.inMemory(cwd);
	const runtime = await pi.createAgentSessionRuntime(createRuntime, { cwd, agentDir, sessionManager });
	if (!themeInited) { initTheme(runtime.services.settingsManager.getTheme(), true); themeInited = true; }
	const terminal = term(sock, hello.cols, hello.rows);
	const mode = new pi.InteractiveMode(runtime, { terminal });
	sock.on("data", (d) => {
		const s = d.toString("utf8");
		const m = s.match(/^\x00RESIZE (\d+) (\d+)\n$/);
		if (m) return terminal.resize(+m[1], +m[2]);
		terminal.onInput?.(s);
	});
	await mode.init();
	log(`window ${hello.id} cwd=${cwd} ready in ${Date.now() - t0}ms`, mem());
	return { mode, runtime };
}

const windows = [];
const server = net.createServer((sock) => {
	sock.once("data", async (buf) => {
		const nl = buf.indexOf(10);
		const hello = JSON.parse(buf.subarray(0, nl).toString());
		hello.id = windows.length + 1;
		try { windows.push(await openWindow(sock, hello)); } catch (e) { log("open failed", e.stack); sock.end(`open failed: ${e.message}\r\n`); }
	});
	sock.on("error", () => {});
});
fs.rmSync(sockPath, { force: true });
server.listen(sockPath, () => { fs.chmodSync(sockPath, 0o600); log("listening", sockPath); });
// Memory probe on SIGUSR2: force GC twice, then log.
process.on("SIGUSR2", async () => { globalThis.gc?.(); await new Promise((r) => setTimeout(r, 500)); globalThis.gc?.(); await new Promise((r) => setTimeout(r, 1500)); log(`probe windows=${windows.length}`, mem()); });
