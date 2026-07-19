import { appendFileSync, existsSync, renameSync, rmSync, statSync } from "fs";

export type RotationConfig = {
  maxBytes: number;
  backups: number;
};

const DEFAULT_MAX_BYTES = 8 * 1024 * 1024;
const DEFAULT_BACKUPS = 3;

function positiveInteger(value: string | undefined, fallback: number): number {
  if (!value || !/^\d+$/.test(value)) return fallback;
  const parsed = Number(value);
  return Number.isSafeInteger(parsed) && parsed > 0 ? parsed : fallback;
}

export function rotationConfigFromEnv(env: NodeJS.ProcessEnv = process.env): RotationConfig {
  return {
    maxBytes: positiveInteger(env.CCX_DIRECT_LOG_MAX_BYTES, DEFAULT_MAX_BYTES),
    backups: positiveInteger(env.CCX_DIRECT_LOG_BACKUPS, DEFAULT_BACKUPS),
  };
}

function newlineTerminated(line: string): string {
  return line.endsWith("\n") ? line : `${line}\n`;
}

function rotate(filePath: string, backups: number) {
  const oldest = `${filePath}.${backups}`;
  if (existsSync(oldest)) rmSync(oldest);
  for (let index = backups - 1; index >= 1; index -= 1) {
    const source = `${filePath}.${index}`;
    if (existsSync(source)) renameSync(source, `${filePath}.${index + 1}`);
  }
  renameSync(filePath, `${filePath}.1`);
}

/** Append one complete line, rotating bounded backup files synchronously if needed. */
export function appendRotatingLine(filePath: string, line: string, config: RotationConfig): void {
  const formatted = newlineTerminated(line);
  const lineBytes = Buffer.byteLength(formatted, "utf8");
  const currentBytes = existsSync(filePath) ? statSync(filePath).size : 0;
  if (currentBytes + lineBytes > config.maxBytes && existsSync(filePath)) {
    rotate(filePath, config.backups);
  }
  appendFileSync(filePath, formatted);
}

function formatArg(arg: unknown): string {
  if (typeof arg === "string") return arg;
  if (arg instanceof Error) return arg.stack || arg.message;
  try {
    return JSON.stringify(arg);
  } catch {
    return String(arg);
  }
}

/**
 * Installs the gateway's direct telemetry policy. Normal lines go only to the
 * rotating file; errors also reach the original stderr writer as a safety sink.
 */
export function installDirectLogFanout(
  filePath: string | undefined,
  config: RotationConfig,
  output: Pick<Console, "log" | "error"> = console,
): void {
  if (!filePath) return;

  const originalError = output.error.bind(output);
  const append = (args: unknown[]) => {
    try {
      appendRotatingLine(filePath, args.map(formatArg).join(" "), config);
    } catch {
      // Logging must never break the local proxy.
    }
  };

  output.log = (...args: unknown[]) => {
    append(args);
  };
  output.error = (...args: unknown[]) => {
    append(args);
    originalError(...args);
  };

}
