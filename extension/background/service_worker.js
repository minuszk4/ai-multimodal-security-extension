/**
 * TrustLens AI — Service Worker (MV3)
 * Background process: quản lý tab events, badge, messaging
 */

const RELATION_GRAPH_BADGE_MAP = {
  STRUCTURAL_CONVERGENCE: {
    text: '?',
    color: '#f59e0b',
    title: 'TrustLens AI · Đồ thị DOM: có đường bằng chứng cấu trúc mạnh',
  },
  BRANCH_CONVERGENCE: {
    text: '?',
    color: '#f59e0b',
    title: 'TrustLens AI · Hai nhánh cùng có tín hiệu; chưa thấy đường DOM ảnh–CTA',
  },
  BRANCH_CONVERGENCE_NO_LINKED_ACTION: {
    text: '?',
    color: '#f59e0b',
    title: 'TrustLens AI · Hai nhánh cùng có tín hiệu; chưa thấy đường DOM ảnh–CTA',
  },
  REVIEW_RELATIONAL_SUPPORT: {
    text: '?',
    color: '#f59e0b',
    title: 'TrustLens AI · Đồ thị DOM: liên hệ ảnh–CTA cần được xem xét',
  },
  SINGLE_MODALITY_SIGNAL: {
    text: '?',
    color: '#f59e0b',
    title: 'TrustLens AI · Chỉ một nhánh có tín hiệu',
  },
};

function getBadgeSpecFromFusionState(state = {}) {
  const { fusionStatus, multimodalDecision, phishingDecision } = state;
  const decision = String(multimodalDecision || '').trim();
  if (!decision) {
    if (phishingDecision === 'PHISHING_SIGNAL') {
      return {
        text: '?',
        color: '#f59e0b',
        title: 'TrustLens AI · Nhánh Phishing ghi nhận tín hiệu rủi ro',
      };
    }
    return null;
  }
  if (decision === 'NO_CONVERGING_EVIDENCE') {
    if (fusionStatus !== 'COMPLETED') return null;
    return {
      text: '✓',
      color: '#10b981',
      title: 'TrustLens AI · Hai nhánh hoàn tất; đồ thị DOM chưa thấy tín hiệu hội tụ',
    };
  }
  return RELATION_GRAPH_BADGE_MAP[decision] || null;
}

function applyBadgeSpec(tabId, spec) {
  if (!tabId || typeof chrome === 'undefined' || !chrome.action) return;
  if (!spec) {
    chrome.action.setBadgeText({ tabId, text: '' });
    if (chrome.action.setTitle) chrome.action.setTitle({ tabId, title: 'TrustLens AI' });
    return;
  }
  chrome.action.setBadgeBackgroundColor({ tabId, color: spec.color });
  chrome.action.setBadgeText({ tabId, text: spec.text });
  if (chrome.action.setTitle && spec.title) {
    chrome.action.setTitle({ tabId, title: spec.title });
  }
}

// ── Tab Events ──────────────────────────────────────────
if (typeof chrome !== 'undefined' && chrome.tabs?.onActivated) {
  chrome.tabs.onActivated.addListener(({ tabId }) => {
    chrome.storage.local.get(`result_v2_${tabId}`, (data) => {
      const result = data[`result_v2_${tabId}`];
      const fusion = result?.fusion;
      const phishing = result?.phishing;
      const heuristic = phishing?.heuristic_analysis;
      const phishingThreat = !fusion?.multimodal_fusion?.decision && phishing && (
        String(phishing.classification || '').toUpperCase() === 'PHISHING'
        || heuristic?.public_url_feed_match === true
        || heuristic?.risk_level === 'CRITICAL'
      );
      const spec = getBadgeSpecFromFusionState({
        fusionStatus: fusion?.status,
        multimodalDecision: fusion?.multimodal_fusion?.decision,
        phishingDecision: phishingThreat ? 'PHISHING_SIGNAL' : null,
      });
      applyBadgeSpec(tabId, spec);
    });
  });
}

if (typeof chrome !== 'undefined' && chrome.tabs?.onUpdated) {
  chrome.tabs.onUpdated.addListener((tabId, changeInfo) => {
    if (changeInfo.status === 'loading') {
      applyBadgeSpec(tabId, null);
      // Xoá cache khi navigate sang trang mới
      chrome.storage.local.remove([`result_${tabId}`, `result_v2_${tabId}`, `media_scan_v2_${tabId}`]);
    }
  });
}

// ── Message Handler ─────────────────────────────────────
if (typeof chrome !== 'undefined' && chrome.runtime?.onMessage) {
  chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
    if (msg.action === 'scanComplete') {
      applyBadgeSpec(msg.tabId, getBadgeSpecFromFusionState(msg));
      sendResponse({ ok: true });
    }
    return true;
  });
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { getBadgeSpecFromFusionState };
}
