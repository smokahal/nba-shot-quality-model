import os
import pickle
import matplotlib
matplotlib.use("Agg")  # non-interactive backend — must be set before any other matplotlib import

from flask import Flask, request, render_template_string
from src.fetch_data import get_player_id, fetch_player_shots, fetch_play_by_play, fetch_player_defender_stats, search_players
from src.features import apply_encoders, infer_defender_pressure, add_score_margin
from src.train import load_model
from src.visualize import plot_shot_chart, plot_hexbin_chart, plot_zone_breakdown, fig_to_base64

app = Flask(__name__)

MODEL_DIR = "models"
CACHE_DIR = "data/cache"
SEASONS = ["2021-22", "2022-23", "2023-24"]

_model = None
_encoders = None

def get_model_and_encoders():
    global _model, _encoders
    if _model is None:
        _model = load_model(MODEL_DIR)
    if _encoders is None:
        with open(os.path.join(MODEL_DIR, "encoders.pkl"), "rb") as f:
            _encoders = pickle.load(f)
    return _model, _encoders


HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>NBA Shot Quality Model</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #0a0f1e;
      color: #e8eaf0;
      min-height: 100vh;
    }
    header {
      background: linear-gradient(135deg, #1a237e 0%, #0d47a1 100%);
      padding: 24px 32px;
      border-bottom: 2px solid #f57f17;
    }
    header h1 { font-size: 1.7rem; font-weight: 700; letter-spacing: 0.5px; }
    header p  { font-size: 0.9rem; color: #90caf9; margin-top: 4px; }
    .container { max-width: 1100px; margin: 0 auto; padding: 32px 24px; }

    .card {
      background: #111827;
      border: 1px solid #1f2937;
      border-radius: 12px;
      padding: 28px;
      margin-bottom: 28px;
    }
    .card h2 { font-size: 1.1rem; color: #f57f17; margin-bottom: 20px; text-transform: uppercase; letter-spacing: 1px; }

    .form-grid {
      display: grid;
      grid-template-columns: 2fr 1fr 1fr 1fr;
      gap: 16px;
      align-items: end;
    }
    @media (max-width: 700px) { .form-grid { grid-template-columns: 1fr; } }

    label { display: block; font-size: 0.78rem; color: #9ca3af; margin-bottom: 6px; text-transform: uppercase; letter-spacing: 0.5px; }
    input[type="text"], select {
      width: 100%;
      background: #1f2937;
      border: 1px solid #374151;
      border-radius: 8px;
      color: #e8eaf0;
      padding: 10px 14px;
      font-size: 0.95rem;
      outline: none;
      transition: border-color 0.2s;
    }
    input[type="text"]:focus, select:focus { border-color: #f57f17; }

    button[type="submit"] {
      background: #f57f17;
      color: #0a0f1e;
      border: none;
      border-radius: 8px;
      padding: 11px 28px;
      font-size: 0.95rem;
      font-weight: 700;
      cursor: pointer;
      width: 100%;
      transition: background 0.2s;
    }
    button[type="submit"]:hover { background: #ff8f00; }
    button[type="submit"]:disabled { background: #4b5563; color: #9ca3af; cursor: not-allowed; }

    .stats-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
      gap: 16px;
      margin-bottom: 28px;
    }
    .stat-box {
      background: #1f2937;
      border-radius: 10px;
      padding: 18px 16px;
      text-align: center;
      border: 1px solid #374151;
    }
    .stat-box .val { font-size: 2rem; font-weight: 700; color: #f57f17; }
    .stat-box .lbl { font-size: 0.75rem; color: #9ca3af; margin-top: 4px; text-transform: uppercase; letter-spacing: 0.5px; }
    .stat-box .diff-pos { color: #4caf50; font-size: 0.9rem; }
    .stat-box .diff-neg { color: #ef5350; font-size: 0.9rem; }

    .charts { display: grid; grid-template-columns: 1fr 1.6fr; gap: 20px; align-items: start; }
    @media (max-width: 800px) { .charts { grid-template-columns: 1fr; } }
    .charts img { width: 100%; border-radius: 10px; border: 1px solid #1f2937; }

    .defender-table { width: 100%; border-collapse: collapse; font-size: 0.9rem; }
    .defender-table th { text-align: left; padding: 8px 12px; color: #9ca3af; font-size: 0.75rem; text-transform: uppercase; border-bottom: 1px solid #1f2937; }
    .defender-table td { padding: 10px 12px; border-bottom: 1px solid #1a2035; }
    .defender-table tr:last-child td { border-bottom: none; }
    .bar-cell { display: flex; align-items: center; gap: 10px; }
    .bar-bg { flex: 1; background: #1f2937; border-radius: 4px; height: 8px; }
    .bar-fill { height: 8px; border-radius: 4px; background: linear-gradient(90deg, #f57f17, #ff8f00); }

    .autocomplete-wrap { position: relative; }
    .autocomplete-list {
      position: absolute; top: 100%; left: 0; right: 0; z-index: 100;
      background: #1f2937; border: 1px solid #f57f17; border-radius: 0 0 8px 8px;
      max-height: 260px; overflow-y: auto; display: none; margin: 0; padding: 0;
    }
    .autocomplete-list li {
      padding: 10px 14px; cursor: pointer; font-size: 0.9rem; list-style: none;
      border-bottom: 1px solid #374151;
    }
    .autocomplete-list li:last-child { border-bottom: none; }
    .autocomplete-list li:hover, .autocomplete-list li.active { background: #f57f17; color: #0a0f1e; }

    .error { background: #2d1515; border: 1px solid #ef5350; border-radius: 8px; padding: 16px; color: #ef9a9a; margin-bottom: 20px; }
    .loading { text-align: center; padding: 40px; color: #9ca3af; }

    .pill {
      display: inline-block;
      background: #1f2937;
      border: 1px solid #374151;
      border-radius: 20px;
      padding: 4px 12px;
      font-size: 0.78rem;
      color: #9ca3af;
      margin-right: 6px;
    }
    .pill.active { background: #f57f17; color: #0a0f1e; border-color: #f57f17; font-weight: 700; }
  </style>
</head>
<body>
  <header>
    <h1>🏀 NBA Shot Quality Model</h1>
    <p>XGBoost · 652,642 shots · 2021-22 → 2023-24 · AUC 0.66</p>
  </header>

  <div class="container">
    <div class="card">
      <h2>Player Analysis</h2>
      <form method="POST" action="/analyze" id="form">
        <div class="form-grid">
          <div>
            <label>Player Name</label>
            <div class="autocomplete-wrap">
              <input type="text" name="player" id="player-input"
                     value="{{ player or '' }}" placeholder="e.g. LeBron"
                     required autocomplete="off">
              <ul class="autocomplete-list" id="autocomplete-list"></ul>
            </div>
          </div>
          <div>
            <label>Mode</label>
            <select name="mode">
              {% for m in ["all", "open", "contested", "clutch", "close_game"] %}
              <option value="{{ m }}" {% if mode == m %}selected{% endif %}>{{ m.replace("_", " ").title() }}</option>
              {% endfor %}
            </select>
          </div>
          <div>
            <label>Chart Style</label>
            <select name="chart">
              <option value="scatter" {% if chart == "scatter" %}selected{% endif %}>Scatter</option>
              <option value="hexbin" {% if chart == "hexbin" %}selected{% endif %}>Hexbin</option>
            </select>
          </div>
          <div>
            <label>&nbsp;</label>
            <button type="submit" id="btn">Analyze</button>
          </div>
        </div>
      </form>
    </div>

    {% if error %}
    <div class="error">⚠️ {{ error }}</div>
    {% endif %}

    {% if stats %}
    <div class="stats-grid">
      <div class="stat-box">
        <div class="val">{{ stats.n_shots }}</div>
        <div class="lbl">Shots Analyzed</div>
      </div>
      <div class="stat-box">
        <div class="val">{{ "%.1f%%"|format(stats.actual_fg * 100) }}</div>
        <div class="lbl">Actual FG%</div>
      </div>
      <div class="stat-box">
        <div class="val">{{ "%.1f%%"|format(stats.avg_xfg * 100) }}</div>
        <div class="lbl">Model xFG%</div>
      </div>
      <div class="stat-box">
        <div class="val">
          {% set diff = stats.actual_fg - stats.avg_xfg %}
          <span class="{{ 'diff-pos' if diff >= 0 else 'diff-neg' }}">
            {{ "%+.1f%%"|format(diff * 100) }}
          </span>
        </div>
        <div class="lbl">vs Expectation</div>
      </div>
    </div>

    <div class="charts">
      <div>
        <img src="data:image/png;base64,{{ chart_img }}" alt="Shot Chart">
      </div>
      <div>
        <img src="data:image/png;base64,{{ zone_img }}" alt="Zone Breakdown">
      </div>
    </div>

    {% if defender_stats %}
    <div class="card" style="margin-top: 28px;">
      <h2>Shooting by Defender Distance ({{ stats.full_name }})</h2>
      <table class="defender-table">
        <thead>
          <tr><th>Proximity</th><th>FGA</th><th>FG%</th><th>Volume</th></tr>
        </thead>
        <tbody>
          {% set max_fga = defender_stats.values()|map(attribute='FGA')|max %}
          {% for dist, s in defender_stats.items() %}
          <tr>
            <td>{{ dist }}</td>
            <td>{{ s.FGA }}</td>
            <td>{{ "%.1f%%"|format(s.FG_PCT * 100) }}</td>
            <td>
              <div class="bar-cell">
                <div class="bar-bg">
                  <div class="bar-fill" style="width: {{ (s.FGA / max_fga * 100)|int }}%"></div>
                </div>
                <span style="font-size:0.8rem; color:#9ca3af; min-width:40px;">{{ "%.0f%%"|format(s.FGA / max_fga * 100) }}</span>
              </div>
            </td>
          </tr>
          {% endfor %}
        </tbody>
      </table>
    </div>
    {% endif %}
    {% endif %}
  </div>

  <script>
    (function () {
      const input = document.getElementById("player-input");
      const list  = document.getElementById("autocomplete-list");
      let active = -1, debounce;

      input.addEventListener("input", function () {
        clearTimeout(debounce);
        const q = this.value.trim();
        if (q.length < 2) { hide(); return; }
        debounce = setTimeout(() => {
          fetch("/search?q=" + encodeURIComponent(q))
            .then(r => r.json())
            .then(data => render(data.results));
        }, 200);
      });

      function render(results) {
        list.innerHTML = "";
        active = -1;
        if (!results.length) { hide(); return; }
        results.forEach((p) => {
          const li = document.createElement("li");
          li.textContent = p.name;
          li.addEventListener("mousedown", () => { input.value = p.name; hide(); });
          list.appendChild(li);
        });
        list.style.display = "block";
      }

      function hide() { list.style.display = "none"; active = -1; }

      input.addEventListener("keydown", function (e) {
        const items = list.querySelectorAll("li");
        if (!items.length) return;
        if (e.key === "ArrowDown") { active = Math.min(active + 1, items.length - 1); highlight(items); e.preventDefault(); }
        else if (e.key === "ArrowUp") { active = Math.max(active - 1, 0); highlight(items); e.preventDefault(); }
        else if (e.key === "Enter" && active >= 0) { input.value = items[active].textContent; hide(); e.preventDefault(); }
        else if (e.key === "Escape") { hide(); }
      });

      function highlight(items) {
        items.forEach((li, i) => li.classList.toggle("active", i === active));
      }

      document.addEventListener("click", function (e) {
        if (!e.target.closest(".autocomplete-wrap")) hide();
      });

      document.getElementById("form").addEventListener("submit", function () {
        hide();
        var btn = document.getElementById("btn");
        btn.disabled = true;
        btn.textContent = "Analyzing…";
      });
    })();
  </script>
</body>
</html>
"""


def _build_filter(df, mode):
    import pandas as pd
    if mode == "all":
        return None
    elif mode == "open":
        return df["defender_pressure"] == "open"
    elif mode == "contested":
        return df["defender_pressure"] == "contested"
    elif mode == "clutch":
        return df["is_clutch"] == 1
    elif mode == "close_game":
        return df.get("is_close_game", pd.Series([False] * len(df))).astype(bool)
    return None


@app.route("/search")
def search():
    q = request.args.get("q", "").strip()
    results = search_players(q, limit=8) if len(q) >= 2 else []
    return {"results": results}


@app.route("/")
def index():
    return render_template_string(HTML, player=None, mode="all", chart="scatter",
                                  stats=None, chart_img=None, zone_img=None,
                                  defender_stats=None, error=None)


@app.route("/analyze", methods=["POST"])
def analyze():
    player_name = request.form.get("player", "").strip()
    mode = request.form.get("mode", "all")
    chart_type = request.form.get("chart", "scatter")

    ctx = dict(player=player_name, mode=mode, chart=chart_type,
               stats=None, chart_img=None, zone_img=None, defender_stats=None, error=None)

    if not player_name:
        ctx["error"] = "Please enter a player name."
        return render_template_string(HTML, **ctx)

    try:
        model, encoders = get_model_and_encoders()

        player_id, full_name = get_player_id(player_name)
        shots_df = fetch_player_shots(player_id, SEASONS, CACHE_DIR)

        if shots_df.empty:
            ctx["error"] = f"No shot data found for {full_name}."
            return render_template_string(HTML, **ctx)

        X, shots_df = apply_encoders(shots_df, encoders)
        shots_df = infer_defender_pressure(shots_df)

        if mode == "close_game":
            game_ids = shots_df["GAME_ID"].unique().tolist()
            pbp_df = fetch_play_by_play(game_ids, CACHE_DIR)
            if not pbp_df.empty:
                shots_df = add_score_margin(shots_df, pbp_df)
            else:
                shots_df["is_close_game"] = False

        filter_mask = _build_filter(shots_df, mode)
        subset = shots_df if filter_mask is None else shots_df[filter_mask]

        if subset.empty:
            ctx["error"] = f"No shots found for {full_name} with filter '{mode}'."
            return render_template_string(HTML, **ctx)

        X_sub = X if filter_mask is None else X.loc[shots_df[filter_mask].index]

        mode_label = {
            "all": "All Shots", "open": "Open Shots", "contested": "Contested Shots",
            "clutch": "Clutch (Q4 ≤2 min)", "close_game": "Close Games (margin ≤5)",
        }.get(mode, mode)
        title = f"{full_name} | 2021–24 | {mode_label}"

        chart_fn = plot_hexbin_chart if chart_type == "hexbin" else plot_shot_chart
        chart_fig = chart_fn(shots_df, model, X, title, filter_mask=filter_mask, return_fig=True)
        zone_fig = plot_zone_breakdown(shots_df, model, X, full_name, filter_mask=filter_mask, return_fig=True)

        chart_img = fig_to_base64(chart_fig) if chart_fig is not None else None
        zone_img = fig_to_base64(zone_fig) if zone_fig is not None else None

        xfg_all = model.predict_proba(X)[:, 1]
        shots_df["xFG"] = xfg_all
        subset_final = shots_df if filter_mask is None else shots_df[filter_mask]
        actual_fg = subset_final["SHOT_MADE_FLAG"].mean()
        avg_xfg = subset_final["xFG"].mean()

        defender_stats = fetch_player_defender_stats(player_id, SEASONS)

        ctx.update(
            player=full_name,
            stats=dict(n_shots=len(subset_final), actual_fg=actual_fg,
                       avg_xfg=avg_xfg, full_name=full_name),
            chart_img=chart_img,
            zone_img=zone_img,
            defender_stats=defender_stats if defender_stats else None,
        )

    except ValueError as e:
        ctx["error"] = str(e)
    except Exception as e:
        ctx["error"] = f"Unexpected error: {e}"

    return render_template_string(HTML, **ctx)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
