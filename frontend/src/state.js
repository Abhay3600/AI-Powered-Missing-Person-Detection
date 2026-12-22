const MAX_ALERTS = 50;

export function createStore(initialState = {}) {
  let state = {
    dashboard: {
      total_persons: 0,
      watchlisted_persons: 0,
      missing_persons: 0,
      suspects: 0,
      persons_of_interest: 0,
      active_cameras: 0,
      total_cameras: 0,
      alerts_today: 0,
      unacknowledged_alerts: 0,
      detections_today: 0,
      detections_last_hour: 0,
    },
    cameras: [],
    alerts: [],
    watchlistActivity: [],
    detectionTimeline: [],
    liveFrames: {},
    wsState: "connecting",
    lastErrorAt: null,
    ...initialState,
  };

  const listeners = new Set();

  function notify() {
    for (const listener of Array.from(listeners)) {
      listener(state);
    }
  }

  return {
    get() {
      return state;
    },
    set(partial) {
      const next = { ...state, ...partial };
      if (Array.isArray(next.alerts) && next.alerts.length > MAX_ALERTS) {
        next.alerts = next.alerts.slice(0, MAX_ALERTS);
      }
      state = next;
      notify();
    },
    update(updater) {
      const next = updater(state);
      if (next && next !== state) {
        if (Array.isArray(next.alerts) && next.alerts.length > MAX_ALERTS) {
          next.alerts = next.alerts.slice(0, MAX_ALERTS);
        }
        state = next;
        notify();
      }
    },
    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  };
}
