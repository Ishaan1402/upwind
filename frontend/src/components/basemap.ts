import type { StyleSpecification } from 'maplibre-gl';

export function basemap(theme: 'dark' | 'light'): StyleSpecification {
  const dark = theme === 'dark';
  const land = dark ? '#171e24' : '#f5f5f2';
  const ink = dark ? '#9fadb7' : '#566572';

  return {
    version: 8,
    glyphs: 'https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf',
    sources: {
      streets: { type: 'vector', url: 'https://tiles.openfreemap.org/planet' },
    },
    layers: [
      { id: 'land', type: 'background', paint: { 'background-color': land } },
      {
        id: 'water', type: 'fill', source: 'streets', 'source-layer': 'water',
        paint: { 'fill-color': dark ? '#0c151e' : '#d5e3ea' },
      },
      {
        id: 'borders', type: 'line', source: 'streets', 'source-layer': 'boundary',
        filter: ['all', ['<=', 'admin_level', 4], ['!=', 'maritime', 1]],
        paint: { 'line-color': ink, 'line-opacity': 0.32, 'line-width': 0.8 },
      },
      {
        id: 'roads', type: 'line', source: 'streets', 'source-layer': 'transportation',
        minzoom: 9,
        filter: ['in', 'class', 'motorway', 'trunk', 'primary', 'secondary'],
        paint: {
          'line-color': ink, 'line-width': 1,
          'line-opacity': ['interpolate', ['linear'], ['zoom'], 9, 0, 13, 0.24],
        },
      },
      {
        id: 'places', type: 'symbol', source: 'streets', 'source-layer': 'place',
        filter: ['in', 'class', 'city', 'town', 'state'],
        layout: {
          'text-field': ['coalesce', ['get', 'name_en'], ['get', 'name']],
          'text-font': ['Noto Sans Regular'],
          'text-size': ['match', ['get', 'class'], 'city', 14, 12],
          'text-padding': 24,
          'symbol-sort-key': ['coalesce', ['get', 'rank'], 99],
        },
        paint: { 'text-color': ink, 'text-halo-color': land, 'text-halo-width': 1.5 },
      },
    ],
  };
}
