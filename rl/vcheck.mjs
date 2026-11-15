// observation layouts and their dataIds; the game version: --version <id> / SPRL_VERSION (tools/rl/version.mjs)
import { SPEnv } from './env.mjs';
import { RL_VERSION } from './version.mjs';
for (const v of [2, 3]) {
  const e = new SPEnv({ envs: 1, configs: ['coop4:NORMAL'], seed: 1, maxMatches: 1, obsVersion: v });
  const s = e.spec(); console.log(JSON.stringify({ ...(RL_VERSION !== 'act2autochess' ? { game: RL_VERSION } : {}), version: v, dataId: s.dataId, dim: s.dim, actions: s.actions, blocks: Object.keys(s.blocks).join(',') }));
  e.close();
}
