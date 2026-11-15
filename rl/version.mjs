// tools/rl/version.mjs — the official game version this process plays (shared/versions.js ids: act2autochess = 二期下, the
// default; act2autochess@V2_1 = 二期上; act3autochess@V3_1 = 规程·序列Ⅰ). Import it before any module of the game: like the
// game's own tools (tools/versions/runtime.mjs) and its version match hosts, a non-default version's data must be the
// process-wide data (server/data.js setData) before the match, sim and content modules are evaluated — several of them read
// getData() as a singleton, so a Match handed another version's `data` alone would mix two data sets.
//   source, first match: argv `--version <id>`, else env SPRL_VERSION, else the default (act2autochess: nothing changes)
// One version per process: SPEnv({ version }) must equal RL_VERSION (py/spenv.py starts each server.mjs with SPRL_VERSION).
import { getVersionData, setData } from '../../server/data.js';
import { DEFAULT_VERSION, versionById, versionSlug } from '../../shared/versions.js';
import { rememberOfficialBounds } from '../../shared/plugins/officialBounds.js';

const quiet = { warn() {}, error() {}, info() {} };
const argv = process.argv.slice(2), at = argv.indexOf('--version');
export const RL_VERSION = (at >= 0 ? argv[at + 1] : null) || process.env.SPRL_VERSION || DEFAULT_VERSION;
if (!versionById(RL_VERSION)) throw new RangeError(`tools/rl: unknown game version ${JSON.stringify(RL_VERSION)} (shared/versions.js)`);
/** The file-system name of the version: act2autochess, act2autochess-v2_1, act3autochess-v3_1, ... (dataId prefix). */
export const RL_VERSION_SLUG = versionSlug(versionById(RL_VERSION));
if (RL_VERSION !== DEFAULT_VERSION) {
  const data = getVersionData(RL_VERSION, { log: quiet });
  if (data.config?.version?.id !== RL_VERSION) throw new Error(`tools/rl: missing built data for ${RL_VERSION} (data/${versionById(RL_VERSION).dir})`);
  setData(data);
  rememberOfficialBounds(data);
}

/** This process's version data (getData() after the switch above; the default: the vanilla data). */
export function versionData() { return getVersionData(RL_VERSION, { log: quiet }); }

/** Throw unless `version` (absent: this process's) is the process's version. */
export function checkVersion(version) {
  const v = version ?? RL_VERSION;
  if (v !== RL_VERSION) throw new Error(`tools/rl: this process plays ${RL_VERSION}; start it with SPRL_VERSION=${v} (or --version ${v}) for ${v}`);
  return v;
}
