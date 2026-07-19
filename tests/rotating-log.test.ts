import {
  existsSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "fs";
import { tmpdir } from "os";
import { join } from "path";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  appendRotatingLine,
  installDirectLogFanout,
  rotationConfigFromEnv,
  type RotationConfig,
} from "../adapters/rotating-log.js";

const temporaryDirectories: string[] = [];

function temporaryLogPath(): string {
  const directory = mkdtempSync(join(tmpdir(), "claude-proxy-rotation-"));
  temporaryDirectories.push(directory);
  return join(directory, "codex-lane.log");
}

afterEach(() => {
  vi.restoreAllMocks();
  for (const directory of temporaryDirectories.splice(0)) {
    rmSync(directory, { recursive: true, force: true });
  }
});

const tinyConfig: RotationConfig = { maxBytes: 7, backups: 3 };

describe("appendRotatingLine", () => {
  it("appends newline-terminated lines below the rotation threshold", () => {
    const path = temporaryLogPath();

    appendRotatingLine(path, "first", { maxBytes: 64, backups: 2 });
    appendRotatingLine(path, "second\n", { maxBytes: 64, backups: 2 });

    expect(readFileSync(path, "utf8")).toBe("first\nsecond\n");
    expect(existsSync(`${path}.1`)).toBe(false);
  });

  it("rotates the active file before appending a line that crosses maxBytes", () => {
    const path = temporaryLogPath();
    writeFileSync(path, "first\n");

    appendRotatingLine(path, "second", { maxBytes: 10, backups: 2 });

    expect(readFileSync(`${path}.1`, "utf8")).toBe("first\n");
    expect(readFileSync(path, "utf8")).toBe("second\n");
  });

  it("retains only the configured number of backup generations", () => {
    const path = temporaryLogPath();

    appendRotatingLine(path, "one", tinyConfig);
    appendRotatingLine(path, "two", tinyConfig);
    appendRotatingLine(path, "three", tinyConfig);
    appendRotatingLine(path, "four", tinyConfig);
    appendRotatingLine(path, "five", tinyConfig);

    expect(readFileSync(path, "utf8")).toBe("five\n");
    expect(readFileSync(`${path}.1`, "utf8")).toBe("four\n");
    expect(readFileSync(`${path}.2`, "utf8")).toBe("three\n");
    expect(readFileSync(`${path}.3`, "utf8")).toBe("two\n");
    expect(existsSync(`${path}.4`)).toBe(false);
  });

  it("uses UTF-8 byte length rather than JavaScript string length when rotating", () => {
    const path = temporaryLogPath();
    writeFileSync(path, "éé\n");

    appendRotatingLine(path, "é", { maxBytes: 7, backups: 2 });

    expect(readFileSync(`${path}.1`, "utf8")).toBe("éé\n");
    expect(readFileSync(path, "utf8")).toBe("é\n");
  });
});

describe("rotationConfigFromEnv", () => {
  it("uses 8 MiB and three backups for missing, invalid, or non-positive values", () => {
    const defaults = { maxBytes: 8 * 1024 * 1024, backups: 3 };

    expect(rotationConfigFromEnv({})).toEqual(defaults);
    expect(
      rotationConfigFromEnv({
        CCX_DIRECT_LOG_MAX_BYTES: "0",
        CCX_DIRECT_LOG_BACKUPS: "not-a-number",
      }),
    ).toEqual(defaults);
    expect(
      rotationConfigFromEnv({
        CCX_DIRECT_LOG_MAX_BYTES: "-1",
        CCX_DIRECT_LOG_BACKUPS: "1.5",
      }),
    ).toEqual(defaults);
  });

  it("parses positive integer environment values", () => {
    expect(
      rotationConfigFromEnv({
        CCX_DIRECT_LOG_MAX_BYTES: "1024",
        CCX_DIRECT_LOG_BACKUPS: "5",
      }),
    ).toEqual({ maxBytes: 1024, backups: 5 });
  });
});

describe("installDirectLogFanout", () => {
  it("writes ordinary logs only to the direct log and mirrors errors to stderr", () => {
    const path = temporaryLogPath();
    const originalLog = vi.fn();
    const originalError = vi.fn();
    const output = { log: originalLog, error: originalError } as Pick<Console, "log" | "error">;

    installDirectLogFanout(path, { maxBytes: 16 * 1024, backups: 2 }, output);
    output.log("ordinary", { count: 1 });
    output.error(new Error("broken"));

    const contents = readFileSync(path, "utf8");
    expect(contents).toContain('ordinary {"count":1}');
    expect(contents).toContain("broken");
    expect(originalLog).not.toHaveBeenCalled();
    expect(originalError).toHaveBeenCalledTimes(1);
  });

  it("leaves existing console behavior unchanged without a direct log path", () => {
    const originalLog = vi.fn();
    const originalError = vi.fn();
    const output = { log: originalLog, error: originalError } as Pick<Console, "log" | "error">;

    installDirectLogFanout(undefined, { maxBytes: 64, backups: 2 }, output);
    output.log("ordinary");
    output.error("problem");

    expect(originalLog).toHaveBeenCalledWith("ordinary");
    expect(originalError).toHaveBeenCalledWith("problem");
  });

  it("swallows append failures while retaining the original error fanout", () => {
    const missingPath = join(tmpdir(), `missing-${Date.now()}`, "codex-lane.log");
    const originalLog = vi.fn();
    const originalError = vi.fn();
    const output = { log: originalLog, error: originalError } as Pick<Console, "log" | "error">;

    installDirectLogFanout(missingPath, { maxBytes: 64, backups: 2 }, output);

    expect(() => output.log("ordinary")).not.toThrow();
    expect(() => output.error("problem")).not.toThrow();
    expect(originalLog).not.toHaveBeenCalled();
    expect(originalError).toHaveBeenCalledWith("problem");
  });
});
