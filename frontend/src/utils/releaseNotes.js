import packageInfo from '../../package.json';

export const BUNDLED_VERSION = packageInfo.version;
export const MOTO_GITHUB_URL = 'https://github.com/Intrafere/MOTO-Autonomous-ASI';
export const releaseNotes = {
  '1.1.12': {
    summary: 'A reliability release: long runs recover better from dropped connections, long prompts, and provider limits, brainstorm submitters keep their validator feedback, and several provider key and sign-in problems are fixed.',
    sections: [
      {
        title: 'Submitters keep their feedback',
        tone: 'feature',
        items: [
          'Aggregator and Autonomous brainstorm submitters no longer erase their rejection feedback after 15 rejections in a row. Each submitter keeps its **last five validator rejections**.',
          'When a prompt runs short of room, MOTO leaves out the optional creativity prompt first, then the oldest rejections. The **most recent rejection is always kept**.',
          'Accepted-submission memory now moves to retrieval before it can push that feedback out of the prompt.',
        ],
      },
      {
        title: 'Prompts that are too long',
        items: [
          'When a model rejects a prompt as too long and the role has a **local fallback model**, MOTO now first leaves out older feedback and optional context and resends to the same provider. The fallback is used only for the smallest prompt, and the role no longer stays on its fallback for the rest of the run.',
          'Rigor theorem discovery and placement now leave out older feedback and retry when the prompt is too long, instead of stopping the attempt.',
        ],
      },
      {
        title: 'Connections that hold up on long runs',
        items: [
          'A model call whose network connection silently dies no longer waits forever. A dropped connection is now noticed within minutes and retried, while a model that is genuinely thinking for hours is never cut off. This covers OpenRouter, xAI Grok, Codex, the API-key providers, vLLM, and LM Studio.',
          'The **possible hung model call** warning now repeats every 25 minutes for as long as a call is still running, instead of appearing once.',
          'Old provider retry messages from an earlier run no longer reappear in Live Activity after a reconnect or restart.',
        ],
      },
      {
        title: 'Provider keys and sign-ins',
        items: [
          '**Anthropic Claude and Amazon Bedrock**: saving an API key no longer fails with "Connection error." on computers with an older **brotli** Python package, which is common with Anaconda and Miniconda.',
          'When MOTO cannot connect to Claude, the error now states the underlying cause, such as a certificate, proxy, or DNS problem.',
          '**OpenRouter**: a saved key is no longer thrown out at startup after one rejected check. MOTO asks for a new key only when OpenRouter itself rejects it twice in a row; a rejection from a proxy, VPN, or antivirus keeps the key.',
          '**xAI Grok**: a brief network failure while refreshing your sign-in is now retried instead of asking you to sign in again.',
        ],
      },
      {
        title: 'OpenRouter free models',
        items: [
          'OpenRouter\'s free-model daily limit is now a timed wait: MOTO waits for OpenRouter\'s reset time instead of retrying every model, and **Retry OpenRouter** clears the free-model cooldowns.',
          'The **openrouter/free** auto-selector is now recognised as a free model, and a rate limit is never recorded as a writing rejection.',
        ],
      },
      {
        title: 'Autonomous Research',
        items: [
          'Stopping and restarting Autonomous Research during paper writing now continues the paper in progress instead of discarding it and starting title selection over.',
          'After a temporary provider error or busy free models, Autonomous Research now **continues where it paused** instead of starting a new topic, so a chosen topic, a paper in progress, or a Tier 3 step is no longer abandoned.',
          'Each new brainstorm topic now starts its own counters, so leftover rejections from the previous topic no longer make it skip its completion reviews.',
        ],
      },
    ],
    closing: 'Stay tuned for SyntheticLib\'s imminent launch!',
  },
};

export function releaseSeenKey(version) {
  return `moto_whats_new_seen:${version}`;
}

export function hasSeenRelease(version) {
  try {
    return localStorage.getItem(releaseSeenKey(version)) === 'true';
  } catch {
    return false;
  }
}

export function markReleaseSeen(version) {
  try {
    localStorage.setItem(releaseSeenKey(version), 'true');
  } catch {
    // Storage restrictions must never block startup or closing the dialog.
  }
}
