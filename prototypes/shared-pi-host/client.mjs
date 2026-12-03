// Thin client: raw tty <-> unix socket. usage: node client.mjs <socket> <cwd> [sessionFile]
import net from "node:net";
const [sockPath, cwd, session] = process.argv.slice(2);
const s = net.createConnection(sockPath, () => {
	s.write(`${JSON.stringify({ cwd, session, cols: process.stdout.columns, rows: process.stdout.rows })}\n`);
	if (process.stdin.isTTY) process.stdin.setRawMode(true);
	process.stdin.on("data", (d) => s.write(d));
	process.stdout.on("resize", () => s.write(`\x00RESIZE ${process.stdout.columns} ${process.stdout.rows}\n`));
});
s.on("data", (d) => process.stdout.write(d));
s.on("close", () => { if (process.stdin.isTTY) process.stdin.setRawMode(false); process.exit(0); });
