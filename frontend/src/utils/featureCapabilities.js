import { CLOUD_ACCESS_PROVIDERS } from './oauthProviders';

// `/api/features` payload -> the frontend capabilities object App and panels use.
export function normalizeFeaturesPayload(payload = {}) {
  const genericMode = Boolean(payload.generic_mode);
  return {
    genericMode,
    lmStudioEnabled: payload.lm_studio_enabled !== false,
    pdfDownloadAvailable: payload.pdf_download_available !== false,
    autonomousDirectorAvailable: !genericMode && payload.autonomous_director_available !== false,
    chatLogCaptureAvailable: !genericMode && payload.chat_log_capture_available === true,
    saveRestartAvailable: !genericMode && payload.save_restart_available === true,
    // Older backends omit a provider flag; desktop then treats it as available.
    ...Object.fromEntries(CLOUD_ACCESS_PROVIDERS.map((provider) => [
      provider.capabilityKey,
      payload[provider.featureFlag] === undefined ? !genericMode : payload[provider.featureFlag] !== false,
    ])),
    syntheticLibProductState: payload.syntheticlib_product_state,
    version: payload.version || '',
    buildCommit: payload.build_commit || '',
    updateChannel: payload.update_channel || 'main',
    apiContractVersion: payload.api_contract_version || '',
  };
}
