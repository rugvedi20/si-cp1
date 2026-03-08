from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DATA = PROJECT_ROOT / "data" / "processed" / "model_dataset.csv"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = OUTPUTS_DIR / "models"


def suitability_color(suitability: float) -> str:
    if suitability > 75:
        return "#0f8c1f"  # high - green
    if suitability >= 50:
        return "#f2e90b"  # moderate - yellow
    return "#ff2a2a"  # low - red


def make_exclusion_zones(df: pd.DataFrame) -> list[dict[str, float]]:
    # Demo exclusion boxes around very low-suitability points for visual planning.
    low_df = df.nsmallest(12, "pred_suitability_score")
    if low_df.empty:
        return []
    picks = [0, len(low_df) // 2, len(low_df) - 1]
    zones = []
    for i, idx in enumerate(picks, start=1):
        row = low_df.iloc[idx]
        lat = float(row["latitude"])
        lon = float(row["longitude"])
        zones.append(
            {
                "name": f"Exclusion Zone {i}",
                "lat_min": round(lat - 0.04, 6),
                "lat_max": round(lat + 0.04, 6),
                "lon_min": round(lon - 0.06, 6),
                "lon_max": round(lon + 0.06, 6),
            }
        )
    return zones


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(MODEL_DATA)
    suitability_model = joblib.load(MODELS_DIR / "best_suitability_model.joblib")
    vulnerability_model = joblib.load(MODELS_DIR / "vulnerability_model.joblib")

    feature_cols = [
        "latitude",
        "longitude",
        "soil_ph",
        "organic_carbon_pct",
        "nitrogen_pct",
        "clay_pct",
        "annual_rainfall_mm",
        "avg_temperature_C",
        "humidity_pct",
        "district_encoded",
    ]
    X = df[feature_cols].copy()

    df["pred_suitability_score"] = suitability_model.predict(X).clip(0, 100)
    df["pred_vulnerability_prob"] = vulnerability_model.predict_proba(X)[:, 1]
    df["pred_vulnerability_flag"] = (df["pred_vulnerability_prob"] >= 0.5).astype(int)

    html_path = OUTPUTS_DIR / "suitability_risk_map.html"
    csv_path = OUTPUTS_DIR / "map_predictions.csv"
    df.to_csv(csv_path, index=False)

    map_center_lat = float(df["latitude"].mean())
    map_center_lon = float(df["longitude"].mean())

    points = []
    for _, row in df.iterrows():
        points.append(
            {
                "lat": round(float(row["latitude"]), 6),
                "lon": round(float(row["longitude"]), 6),
                "species": str(row["species"]),
                "district": str(row["district"]),
                "suitability": round(float(row["pred_suitability_score"]), 2),
                "risk": round(float(row["pred_vulnerability_prob"]), 3),
                "color": suitability_color(float(row["pred_suitability_score"])),
            }
        )

    species_list = sorted(df["species"].astype(str).unique().tolist())
    exclusion_zones = make_exclusion_zones(df)

    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Suitability and Vulnerability Map</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
  <style>
    body {{ margin: 0; font-family: Arial, sans-serif; }}
    #map {{ height: 100vh; width: 100%; }}
    .legend {{
      background: rgba(255,255,255,0.95);
      border: 2px solid #555;
      border-radius: 8px;
      padding: 10px 12px;
      line-height: 1.5;
      font-size: 14px;
      box-shadow: 0 3px 12px rgba(0,0,0,0.18);
    }}
    .legend-title {{ font-weight: 700; margin-bottom: 6px; }}
    .swatch {{ display:inline-block; width:13px; height:13px; margin-right:7px; vertical-align:middle; }}
  </style>
</head>
<body>
  <div id="map"></div>
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <script>
    const data = {json.dumps(points)};
    const speciesList = {json.dumps(species_list)};
    const exclusionZones = {json.dumps(exclusion_zones)};

    const map = L.map('map').setView([{map_center_lat}, {map_center_lon}], 9);

    const osm = L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
      maxZoom: 19, attribution: '&copy; OpenStreetMap contributors'
    }}).addTo(map);
    const cartoPositron = L.tileLayer('https://{{s}}.basemaps.cartocdn.com/light_all/{{z}}/{{x}}/{{y}}{{r}}.png', {{
      maxZoom: 19, attribution: '&copy; OpenStreetMap &copy; CARTO'
    }});
    const cartoVoyager = L.tileLayer('https://{{s}}.basemaps.cartocdn.com/rastertiles/voyager/{{z}}/{{x}}/{{y}}{{r}}.png', {{
      maxZoom: 19, attribution: '&copy; OpenStreetMap &copy; CARTO'
    }});

    function markerFor(p, color, radius) {{
      const marker = L.circleMarker([p.lat, p.lon], {{
        radius: radius,
        color: color,
        fillColor: color,
        fillOpacity: 0.85,
        weight: 1.2
      }});
      marker.bindPopup(
        `<b>${{p.species}}</b><br/>District: ${{p.district}}<br/>Suitability: ${{p.suitability}}<br/>Vulnerability: ${{p.risk}}`
      );
      return marker;
    }}

    const allObs = L.layerGroup();
    const highSuit = L.layerGroup();
    const modSuit = L.layerGroup();
    const lowSuit = L.layerGroup();
    const highVuln = L.layerGroup();
    const prioritySites = L.layerGroup();
    const exclusionLayer = L.layerGroup();

    const speciesLayers = {{}};
    speciesList.forEach(s => {{
      speciesLayers[s] = L.layerGroup();
    }});

    data.forEach(p => {{
      allObs.addLayer(markerFor(p, p.color, 6));

      if (p.suitability > 75) {{
        highSuit.addLayer(markerFor(p, '#0f8c1f', 6));
      }} else if (p.suitability >= 50) {{
        modSuit.addLayer(markerFor(p, '#f2e90b', 6));
      }} else {{
        lowSuit.addLayer(markerFor(p, '#ff2a2a', 6));
      }}

      if (p.risk > 0.7) {{
        highVuln.addLayer(markerFor(p, '#7e22ce', 7));
      }}

      if (p.suitability > 80 && p.risk < 0.4) {{
        prioritySites.addLayer(markerFor(p, '#1d4ed8', 8));
      }}

      speciesLayers[p.species].addLayer(markerFor(p, p.color, 6));
    }});

    exclusionZones.forEach(z => {{
      const rect = L.rectangle([[z.lat_min, z.lon_min], [z.lat_max, z.lon_max]], {{
        color: '#2563eb',
        weight: 2,
        fillColor: '#93c5fd',
        fillOpacity: 0.35
      }});
      rect.bindPopup(`<b>${{z.name}}</b><br/>Planning exclusion zone`);
      exclusionLayer.addLayer(rect);
    }});

    allObs.addTo(map);
    highSuit.addTo(map);
    modSuit.addTo(map);
    prioritySites.addTo(map);
    exclusionLayer.addTo(map);

    const baseMaps = {{
      "openstreetmap": osm,
      "CartoDB Positron": cartoPositron,
      "CartoDB Voyager": cartoVoyager
    }};

    const overlays = {{
      "All Observations": allObs,
      "High Suitability (>75)": highSuit,
      "Moderate Suitability (50-75)": modSuit,
      "Low Suitability (<50)": lowSuit,
      "High Vulnerability (>0.7)": highVuln,
      "Priority Sites (Suit>80 & Vuln<0.4)": prioritySites,
      "Excluded Water Bodies": exclusionLayer
    }};

    speciesList.forEach(s => {{
      overlays[`Plant: ${{s}}`] = speciesLayers[s];
    }});

    L.control.layers(baseMaps, overlays, {{collapsed: false}}).addTo(map);
    L.control.scale({{imperial: true, metric: true}}).addTo(map);

    const legend = L.control({{position: 'bottomleft'}});
    legend.onAdd = function() {{
      const div = L.DomUtil.create('div', 'legend');
      div.innerHTML = `
        <div class="legend-title">Suitability Legend</div>
        <div><span class="swatch" style="background:#0f8c1f"></span>High (&gt;75)</div>
        <div><span class="swatch" style="background:#f2e90b"></span>Moderate (50-75)</div>
        <div><span class="swatch" style="background:#ff2a2a"></span>Low (&lt;50)</div>
        <div style="margin-top:6px;"><span class="swatch" style="background:#7e22ce"></span>High Vulnerability (&gt;0.7)</div>
        <div><span class="swatch" style="background:#1d4ed8"></span>Priority Site</div>
      `;
      return div;
    }};
    legend.addTo(map);
  </script>
</body>
</html>"""

    html_path.write_text(html, encoding="utf-8")

    print("GIS mapping complete.")
    print(f"Saved map: {html_path}")
    print(f"Saved map predictions: {csv_path}")


if __name__ == "__main__":
    main()

