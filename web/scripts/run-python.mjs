import { spawnSync } from "node:child_process";

const script = process.argv[2];
const args = process.argv.slice(3);

if (!script) {
  console.error("Missing Python script path");
  process.exit(1);
}

const candidates = process.platform === "win32"
  ? [".venv\\Scripts\\python.exe", "py", "python", "python3"]
  : [".venv/bin/python", "python", "python3", "py"];

for (const command of candidates) {
  const result = spawnSync(command, [script, ...args], { stdio: "inherit" });

  if (result.error?.code === "ENOENT") {
    continue;
  }

  process.exit(result.status ?? 1);
}

console.error("No Python command found. Tried: " + candidates.join(", "));
process.exit(1);
