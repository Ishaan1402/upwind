import { subscribe, type StreamCallbacks } from './stream';
export type { StreamCallbacks } from './stream';
import type { AqiResponse, LocationInfo } from '../types/aqi';

const API_BASE = import.meta.env.VITE_API_BASE ?? '/api';

/**
 * Fire-and-forget user-behavior ping for the observability dashboard.
 * Never blocks or throws; keepalive so it survives page unload.
 */
export function trackEvent(event: string, detail?: string): void {
  try {
    fetch(`${API_BASE}/events`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ event, detail: detail || null }),
      keepalive: true,
    }).catch(() => {});
  } catch (_) { /* observability must never break the app */ }
}

/** Human-readable location detail for event pings. */
export function locationDetail(location: Pick<LocationInfo, 'lat' | 'lon' | 'name' | 'zip_code'>): string {
  return (
    location?.zip_code ||
    location?.name ||
    (location ? `${Number(location.lat).toFixed(4)},${Number(location.lon).toFixed(4)}` : '')
  );
}

async function fetchWithTimeout(url: string): Promise<Response> {
  for (const timeout of [10000, 12000]) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeout);
    try {
      const res = await fetch(url, { signal: controller.signal });
      if (![502, 503, 504].includes(res.status) || timeout === 12000) return res;
    } catch {
      if (timeout === 12000) break;
    } finally {
      clearTimeout(timer);
    }
  }
  throw new Error('Unable to load the reading. Please try again.');
}

export async function fetchAqiData(query: string): Promise<AqiResponse> {
  const isZip = /^\d{5}$/.test(query.trim());
  const paramKey = isZip ? 'zip' : 'query';
  const res = await fetchWithTimeout(`${API_BASE}/aqi?${paramKey}=${encodeURIComponent(query)}`);
  
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Failed to fetch AQI' }));
    throw new Error(err.detail || 'Failed to fetch AQI data');
  }
  
  return res.json();
}

export async function fetchAqiByCoords(lat: number, lon: number): Promise<AqiResponse> {
  const res = await fetchWithTimeout(`${API_BASE}/aqi?lat=${lat}&lon=${lon}`);
  
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Failed to fetch AQI' }));
    throw new Error(err.detail || 'Failed to fetch AQI data');
  }

  return res.json();
}

export function streamWhyExplanation(location: any, observation: any, callbacks: StreamCallbacks, observationToken?: string | null): () => void {
  const params = new URLSearchParams({
    lat: String(location.lat),
    lon: String(location.lon),
    zip_code: location.zip_code || '',
    city: location.city || '',
    state: location.state || '',
    name: location.name || '',
    country_code: location.country_code || '',
    observation_token: observationToken || '',
    aqi: String(observation.aqi ?? 50),
    primary_pollutant: observation.primary_pollutant || 'PM2.5',
    category: observation.category || 'Moderate'
  });

  const url = `${API_BASE}/why/stream?${params.toString()}`;
  return subscribe(new EventSource(url), callbacks);
}
