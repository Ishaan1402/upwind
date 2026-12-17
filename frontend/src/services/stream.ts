export interface StreamCallbacks {
  onToolStart?: (data: { step: string; label: string }) => void;
  onToolDone?: (data: { step: string; label: string; duration_ms: number; status: string; result?: string }) => void;
  onSignalsReady?: (data: any) => void;
  onToken?: (token: string) => void;
  onComplete?: (data: { narrative: string; completion_ms?: number; fallback_used?: boolean; execution_trace: any[] }) => void;
  onError?: (err: Error) => void;
}

// Never let EventSource reconnect and concatenate two generations.
export function subscribe(source: EventSource, callbacks: StreamCallbacks, deadlineMs = 35000) {
  let closed = false;
  const close = () => {
    if (closed) return;
    closed = true;
    clearTimeout(timer);
    source.close();
  };
  const fail = (message: string) => {
    if (closed) return;
    close();
    callbacks.onError?.(new Error(message));
  };
  const timer = setTimeout(() => fail('The explanation took too long. Please try again.'), deadlineMs);
  source.onerror = () => fail('The connection ended early. Retry or refresh the reading.');
  function listen(event: string, receive: (payload: any) => void) {
    source.addEventListener(event, (e) => {
      if (closed) return;
      try {
        receive(JSON.parse((e as MessageEvent).data));
      } catch {
        fail('The explanation was incomplete. Please try again.');
      }
    });
  }
  listen('tool_start', data => callbacks.onToolStart?.(data));
  listen('tool_done', data => callbacks.onToolDone?.(data));
  listen('signals_ready', data => callbacks.onSignalsReady?.(data));
  listen('llm_token', data => {
    if (typeof data.token !== 'string') throw new Error();
    callbacks.onToken?.(data.token);
  });
  listen('complete', data => {
    if (typeof data.narrative !== 'string' || !data.narrative.trim()) throw new Error();
    close();
    callbacks.onComplete?.(data);
  });
  return close;
}
