import React, { useState, useEffect } from 'react';
import type { CoverageInfo, LocationInfo, ObservationInfo, WhyResponse } from './types/aqi';
import { Wind, Sun, Moon } from 'lucide-react';
import { SearchBar } from './components/SearchBar';
import { MapView } from './components/MapView';
import { AqiCard } from './components/AqiCard';
import { WhyDrawer } from './components/WhyDrawer';
import { fetchAqiData, fetchAqiByCoords, trackEvent, locationDetail } from './services/api';

type Selection = string | { lat: number; lon: number };

export const App: React.FC = () => {
  const [location, setLocation] = useState<LocationInfo | null>(null);
  const [observation, setObservation] = useState<ObservationInfo | null>(null);
  const [coverage, setCoverage] = useState<CoverageInfo | null>(null);
  const [observationToken, setObservationToken] = useState<string | null>(null);
  const [whyData, setWhyData] = useState<WhyResponse | null>(null);
  const [loadingAqi, setLoadingAqi] = useState<boolean>(false);
  const [errorAqi, setErrorAqi] = useState<string | null>(null);

  const [drawerOpen, setDrawerOpen] = useState<boolean>(false);
  const [theme, setTheme] = useState<'dark' | 'light'>(() => {
    try {
      return localStorage.getItem('upwind-theme') === 'light' ? 'light' : 'dark';
    } catch {
      return 'dark';
    }
  });
  const selection = React.useRef<Selection>('90210');
  const reqIdRef = React.useRef(0);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem('upwind-theme', theme);
    } catch {}
  }, [theme]);

  useEffect(() => {
    const restoreTheme = () => {
      try {
        setTheme(localStorage.getItem('upwind-theme') === 'light' ? 'light' : 'dark');
      } catch {}
    };
    window.addEventListener('pageshow', restoreTheme);
    window.addEventListener('storage', restoreTheme);
    return () => {
      window.removeEventListener('pageshow', restoreTheme);
      window.removeEventListener('storage', restoreTheme);
    };
  }, []);

  const toggleTheme = () => setTheme(prev => (prev === 'dark' ? 'light' : 'dark'));

  // Restore the last public place when returning from Evidence.
  useEffect(() => {
    loadReading(history.state?.upwindPlace || '90210');
  }, []);

  // Enforce tab title to Upwind
  useEffect(() => {
    document.title = 'Upwind';
  }, []);

  // Auto-clear error toast after 4 seconds
  useEffect(() => {
    if (errorAqi) {
      const timer = setTimeout(() => setErrorAqi(null), 4000);
      return () => clearTimeout(timer);
    }
  }, [errorAqi]);

  const loadReading = async (query: Selection) => {
    const reqId = ++reqIdRef.current;
    setLoadingAqi(true);
    setErrorAqi(null);
    try {
      const res = typeof query === 'string'
        ? await fetchAqiData(query)
        : await fetchAqiByCoords(query.lat, query.lon);
      if (reqId !== reqIdRef.current) return;
      selection.current = query;
      setLocation(res.location);
      setObservation(res.observation);
      setCoverage(res.coverage ?? null);
      setObservationToken(res.observation_token ?? null);
      setWhyData(null);
      trackEvent('aqi_view', locationDetail(res.location));
      // Never put device coordinates or signed tokens in the URL or history.
      const place = res.location.zip_code || (typeof query === 'string' ? query : res.location.city);
      try {
        history.replaceState({ ...history.state, upwindPlace: place }, '');
      } catch {
        // History may be unavailable in embedded browsers.
      }
    } catch (error) {
      if (reqId !== reqIdRef.current) return;
      setDrawerOpen(false);
      setErrorAqi(error instanceof Error ? error.message : 'Unable to load the reading.');
    } finally {
      if (reqId === reqIdRef.current) setLoadingAqi(false);
    }
  };

  const handleMapClick = (lat: number, lon: number) => loadReading({ lat, lon });

  const handleShowWhy = () => {
    if (location) trackEvent('why_open', locationDetail(location));
    setDrawerOpen(true);
  };

  return (
    <div className="app-layout">
      {/* Header Bar */}
      <header className="app-header">
        <div className="header-brand">
          <div className="brand-logo">
            <Wind size={22} className="text-accent" />
          </div>
          <div>
            <h1 className="brand-title">Upwind</h1>
          </div>
        </div>

        <SearchBar
          onSearch={loadReading}
          onLocate={handleMapClick}
          onError={(msg) => setErrorAqi(msg)}
          loading={loadingAqi}
          displayQuery={location?.zip_code || location?.name || ''}
        />
        <div className="header-actions">
          <a href="/evidence/" className="evidence-link">Evidence</a>
          <button
            type="button"
            className="theme-toggle-btn"
            onClick={toggleTheme}
            aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
            title={theme === 'dark' ? 'Light mode' : 'Dark mode'}
          >
            {theme === 'dark' ? <Sun size={16} /> : <Moon size={16} />}
          </button>
        </div>
      </header>

      {/* Main Map View */}
      <main className="app-main">
        <MapView
          location={location}
          observation={observation}
          whyData={whyData}
          theme={theme}
          onMapClick={handleMapClick}
        />

        {errorAqi && (
          <div className="error-toast" role="alert">
            <span>{errorAqi}</span>
          </div>
        )}

        {/* AQI Badge Card floating on top of map */}
        {location && observation && (
          <div className={`aqi-card-overlay ${drawerOpen ? 'is-drawer-open' : ''}`}>
            <AqiCard
              location={location}
              observation={observation}
              coverage={coverage}
              onShowWhy={handleShowWhy}
              loadingWhy={loadingAqi}
            />
          </div>
        )}
      </main>

      {/* Real-time SSE Explanation Drawer */}
      <WhyDrawer
        isOpen={drawerOpen}
        refreshing={loadingAqi}
        onRetry={() => loadReading(selection.current)}
        onClose={() => setDrawerOpen(false)}
        location={location}
        observation={observation}
        coverage={coverage}
        observationToken={observationToken}
        onSignalsReady={(data) => {
          if (location && observation) {
            setWhyData({
              location,
              observation,
              signals: data.signals || [],
              hypotheses: data.hypotheses || [],
              open_questions: data.open_questions || [],
              narrative: '',
              map_layers: data.map_layers,
              execution_trace: data.execution_trace,
              coverage: data.coverage
            });
          }
        }}
      />
    </div>
  );
};

export default App;
