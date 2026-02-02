import pandas as pd
import numpy as np
import json
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash
from dash import dcc, html
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("LOADING APPLE STOCK LSTM PREMIUM DASHBOARD")
print("=" * 80)

# Load saved data
print("\n[1/3] Loading saved data...")
try:
    df = pd.read_csv('stock_data.csv', index_col=0, parse_dates=True)
    print(f"✓ Loaded stock data: {len(df)} rows")

    with open('model_metrics.json', 'r') as f:
        metrics = json.load(f)
    print(f"✓ Loaded model metrics - Last updated: {metrics['last_update']}")

except FileNotFoundError as e:
    print(f"\n❌ ERROR: Required files not found!")
    print(f"   Please run 'train_model.py' first to train and save the model.")
    exit(1)

# Prepare data
print("\n[2/3] Preparing dashboard data...")
last_100_days = df.tail(100).copy()
current_price = metrics['current_price']
predicted_price = metrics['predicted_price']
price_change = metrics['price_change']
percent_change = metrics['percent_change']
# Baseline (naive "tomorrow = today") for test split to compare vs LSTM
close_series = df['Close'].values
train_size = int(len(close_series) * 0.8)
if train_size >= 2:
    naive_pred = close_series[train_size-1:-1]
    y_test_baseline = close_series[train_size:]
    baseline_rmse = float(np.sqrt(np.mean((y_test_baseline - naive_pred) ** 2)))
    baseline_mae = float(np.mean(np.abs(y_test_baseline - naive_pred)))
    residuals = y_test_baseline - naive_pred
else:
    baseline_rmse = baseline_mae = None
    residuals = np.array([])
print(f"✓ Dashboard data prepared")

# Create dashboard
print("\n[3/3] Building premium dashboard...")

app = dash.Dash(__name__)
app.title = " Prediction Of Apple stock Price "

# Custom CSS (ENERGETIC + CLEAN + INTERACTIVE)
app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
            * { font-family: 'Inter', sans-serif; box-sizing: border-box; }

            body {
                margin: 0;
                background: #f3f4f6;
                min-height: 100vh;
                overflow-x: hidden;
            }

            @keyframes fadeInUp {
                from { opacity: 0; transform: translateY(10px); }
                to { opacity: 1; transform: translateY(0); }
            }

            .metric-card {
                animation: fadeInUp 0.4s ease-out;
                transition: box-shadow 0.2s ease, transform 0.2s ease;
            }
            .metric-card:hover {
                transform: translateY(-3px);
                box-shadow: 0 10px 20px rgba(15,23,42,0.08) !important;
            }

            .chart-container {
                animation: fadeInUp 0.5s ease-out;
                transition: box-shadow 0.2s ease, transform 0.2s ease;
            }
            .chart-container:hover {
                transform: translateY(-2px);
                box-shadow: 0 10px 24px rgba(15,23,42,0.06) !important;
            }

            .header-wrap {
                background: linear-gradient(120deg, #0f172a, #1d4ed8);
                border-bottom: 1px solid rgba(255,255,255,0.08);
                box-shadow: 0 18px 40px rgba(15,23,42,0.45);
            }

            .page-wrap {
                max-width: 1280px;
                margin: 0 auto;
                padding: 0 18px 40px 18px;
            }
        </style>
    </head>
    <body>{%app_entry%}<footer>{%config%}{%scripts%}{%renderer%}</footer></body>
</html>
'''

# Unified container style (clean, academic)
CARD_STYLE = {
    'backgroundColor': '#ffffff',
    'padding': '20px',
    'borderRadius': '18px',
    'margin': '18px 10px',
    'boxShadow': '0 10px 24px rgba(15,23,42,0.08)',
    'border': '1px solid rgba(226,232,240,0.9)'
}

app.layout = html.Div(
    [
        # Header
        html.Div([
            html.Div([
                html.H1(
                    ["Prediction of Apple Stock Price Using Machine Learning"],
                    style={
                        'textAlign': 'center',
                        'color': 'white',
                        'marginBottom': '6px',
                        'fontSize': '34px',
                        'fontWeight': '700',
                        'letterSpacing': '-0.5px'
                    }
                ),
                html.H3(
                    "LSTM Model • Time Series Forecasting",
                    style={
                        'textAlign': 'center',
                        'color': 'rgba(226,232,240,0.95)',
                        'marginTop': '0px',
                        'fontWeight': '400',
                        'fontSize': '15px',
                        'letterSpacing': '0.8px'
                    }
                ),
                html.Div(
                    [
                        html.Span("⟳ "),
                        html.Span(
                            f"Metrics updated: {metrics['last_update']} • Market data through: {df.index[-1].strftime('%Y-%m-%d')}",
                            style={'color': 'rgba(226,232,240,0.9)', 'fontSize': '12px', 'fontWeight': '500'}
                        )
                    ],
                    style={'textAlign': 'center', 'marginTop': '10px'}
                )
            ], style={'padding': '34px 18px'})
        ], className='header-wrap', style={'marginBottom': '22px', 'borderRadius': '0 0 28px 28px'}),

        # Layout with sidebar + main content
        html.Div([
            # Sidebar
            html.Div([
                html.Div("Navigation", style={'color': '#0f172a', 'fontWeight': '700', 'fontSize': '14px', 'marginBottom': '8px'}),
                html.Ul([
                    html.Li(html.A("Overview", href="#tab-overview", style={'color': '#1f2937', 'textDecoration': 'none', 'fontWeight': '600'})),
                    html.Li(html.A("Metrics & Performance", href="#tab-metrics", style={'color': '#1f2937', 'textDecoration': 'none', 'fontWeight': '600'})),
                    html.Li(html.A("Price & Volume", href="#tab-price", style={'color': '#1f2937', 'textDecoration': 'none', 'fontWeight': '600'})),
                    html.Li(html.A("Indicators", href="#tab-indicators", style={'color': '#1f2937', 'textDecoration': 'none', 'fontWeight': '600'})),
                    html.Li(html.A("Prediction", href="#tab-prediction", style={'color': '#1f2937', 'textDecoration': 'none', 'fontWeight': '600'})),
                ], style={'listStyleType': 'none', 'paddingLeft': '0', 'lineHeight': '1.8'}),
                html.Div([
                    html.Div("Developer", style={'color': '#0f172a', 'fontWeight': '700', 'fontSize': '14px', 'marginBottom': '4px'}),
                    html.Div("Janak Sapkota", style={'color': '#111827', 'fontSize': '13px', 'fontWeight': '600'}),
                    html.Div("Roll No: 34 B", style={'color': '#6b7280', 'fontSize': '12px', 'fontWeight': '500'})
                ], style={**CARD_STYLE, 'margin': '16px 0', 'padding': '14px'})
            ], className='sidebar', style={
                'width': '240px',
                'minWidth': '240px',
                'marginRight': '16px',
                'position': 'sticky',
                'top': '18px',
                'height': 'fit-content'
            }),

            # Main Content with tabs (acts like separate pages)
            html.Div([
                dcc.Tabs(id='tabs', value='overview', children=[
                dcc.Tab(label='Overview', value='overview', id='tab-overview', children=[
                    # Project overview & data summary
                    html.Div([
                        html.Div([
                            html.H3(
                                "Project Overview",
                                style={'color': '#0f172a', 'marginBottom': '10px', 'fontSize': '20px', 'fontWeight': '900'}
                            ),
                            html.P(
                                "This dashboard presents an end-to-end Apple stock price prediction system. "
                                "Historical data from Yahoo Finance is cleaned, feature-engineered and used to train a uni-variate "
                                "Long Short-Term Memory (LSTM) neural network that predicts the next-day closing price.",
                                style={'color': '#475569', 'fontSize': '14px', 'lineHeight': '1.6', 'marginBottom': '8px'}
                            ),
                            html.Ul([
                                html.Li("Data period: " + df.index[0].strftime('%d %b %Y') + "  →  " + df.index[-1].strftime('%d %b %Y')),
                                html.Li(f"Total trading days used: {len(df)}"),
                                html.Li(f"Train / Test split: 80% / 20% (sequence length: {metrics['sequence_length']} days)"),
                                html.Li("Target variable: daily closing price of Apple (AAPL)"),
                            ], style={'color': '#64748b', 'fontSize': '13px', 'paddingLeft': '20px', 'marginTop': '6px'})
                        ], style={**CARD_STYLE, 'flex': '1', 'margin': '10px'}),

                        html.Div([
                            html.H3(
                                "Input Features & Technical Indicators",
                                style={'color': '#0f172a', 'marginBottom': '10px', 'fontSize': '20px', 'fontWeight': '900'}
                            ),
                            html.P(
                                "Even though the LSTM predicts only the closing price series (uni-variate), "
                                "several technical indicators are engineered to better understand market behaviour:",
                                style={'color': '#475569', 'fontSize': '14px', 'lineHeight': '1.6', 'marginBottom': '8px'}
                            ),
                            html.Ul([
                                html.Li("50-Day & 200-Day Moving Averages (MA₅₀, MA₂₀₀) – capture short-term vs long-term trend."),
                                html.Li("Relative Strength Index (RSI) – momentum oscillator (0–100) for overbought / oversold zones."),
                                html.Li("Bollinger Bands – volatility-based upper and lower bands around the moving average."),
                                html.Li("Daily Return & 30-day Volatility – percentage price change and rolling standard deviation."),
                            ], style={'color': '#64748b', 'fontSize': '13px', 'paddingLeft': '20px', 'marginTop': '6px'}),
                            html.Div(
                                "These indicators are visualised below to justify the model design in a clear, academic way.",
                                style={'color': '#4b5563', 'fontSize': '13px', 'marginTop': '10px', 'fontWeight': '500'}
                            )
                        ], style={**CARD_STYLE, 'flex': '1', 'margin': '10px'}),
                    ], style={'display': 'flex', 'flexWrap': 'wrap', 'justifyContent': 'center'})
                ]),

                dcc.Tab(label='Metrics & Performance', value='metrics', id='tab-metrics', children=[
                    # Key Metrics
                    html.Div([
                        html.Div([
                            html.Div("AAPL", style={
                                'width': '40px', 'height': '40px', 'borderRadius': '999px',
                                'display': 'flex', 'alignItems': 'center', 'justifyContent': 'center',
                                'fontWeight': '700', 'fontSize': '13px', 'color': 'white',
                                'background': '#2563eb',
                                'marginBottom': '10px'
                            }),
                            html.Div("Current Price", style={'color': '#64748b', 'fontSize': '13px', 'fontWeight': '800', 'textTransform': 'uppercase', 'letterSpacing': '1px', 'marginBottom': '8px'}),
                            html.Div(f"${current_price:.2f}", style={'fontSize': '32px', 'fontWeight': '700', 'color': '#111827', 'marginBottom': '6px'}),
                            html.Div(f"{df.index[-1].strftime('%B %d, %Y')}", style={'color': '#94a3b8', 'fontSize': '13px', 'fontWeight': '600'})
                        ], className='metric-card', style={'flex': '1', 'padding': '20px', 'backgroundColor': '#ffffff', 'borderRadius': '16px', 'margin': '10px', 'boxShadow': '0 8px 20px rgba(15,23,42,0.06)', 'border': '1px solid #e5e7eb', 'minWidth': '220px'}),

                        html.Div([
                            html.Div("ML", style={
                                'width': '40px', 'height': '40px', 'borderRadius': '999px',
                                'display': 'flex', 'alignItems': 'center', 'justifyContent': 'center',
                                'fontWeight': '700', 'fontSize': '13px', 'color': 'white',
                                'background': '#4f46e5',
                                'marginBottom': '10px'
                            }),
                            html.Div("AI Prediction", style={'color': '#64748b', 'fontSize': '13px', 'fontWeight': '800', 'textTransform': 'uppercase', 'letterSpacing': '1px', 'marginBottom': '8px'}),
                            html.Div(f"${predicted_price:.2f}", className='pulse-animation', style={'fontSize': '40px', 'fontWeight': '900', 'color': '#22c55e' if price_change >= 0 else '#ef4444', 'marginBottom': '8px'}),
                            html.Div([html.Span('▲ ' if price_change >= 0 else '▼ '), html.Span(f"${abs(price_change):.2f} ({abs(percent_change):.2f}%)")],
                                     style={'color': '#16a34a' if price_change >= 0 else '#dc2626', 'fontSize': '14px', 'fontWeight': '800', 'padding': '6px 12px', 'backgroundColor': '#dcfce7' if price_change >= 0 else '#fee2e2', 'borderRadius': '999px', 'display': 'inline-block'})
                        ], className='metric-card', style={'flex': '1', 'padding': '20px', 'backgroundColor': '#ffffff', 'borderRadius': '16px', 'margin': '10px', 'boxShadow': '0 8px 20px rgba(15,23,42,0.06)', 'border': '1px solid #e5e7eb', 'minWidth': '220px'}),

                        html.Div([
                            html.Div("R²", style={
                                'width': '40px', 'height': '40px', 'borderRadius': '999px',
                                'display': 'flex', 'alignItems': 'center', 'justifyContent': 'center',
                                'fontWeight': '700', 'fontSize': '13px', 'color': 'white',
                                'background': '#16a34a',
                                'marginBottom': '10px'
                            }),
                            html.Div("Model Accuracy", style={'color': '#64748b', 'fontSize': '13px', 'fontWeight': '800', 'textTransform': 'uppercase', 'letterSpacing': '1px', 'marginBottom': '8px'}),
                            html.Div(f"{metrics['test_r2']*100:.1f}%", style={'fontSize': '32px', 'fontWeight': '700', 'color': '#16a34a', 'marginBottom': '6px'}),
                            html.Div(f"RMSE: ${metrics['test_rmse']:.2f}", style={'color': '#94a3b8', 'fontSize': '13px', 'fontWeight': '600'})
                        ], className='metric-card', style={'flex': '1', 'padding': '20px', 'backgroundColor': '#ffffff', 'borderRadius': '16px', 'margin': '10px', 'boxShadow': '0 8px 20px rgba(15,23,42,0.06)', 'border': '1px solid #e5e7eb', 'minWidth': '220px'}),

                        html.Div([
                            html.Div("VOL", style={
                                'width': '40px', 'height': '40px', 'borderRadius': '999px',
                                'display': 'flex', 'alignItems': 'center', 'justifyContent': 'center',
                                'fontWeight': '700', 'fontSize': '12px', 'color': 'white',
                                'background': '#0ea5e9',
                                'marginBottom': '10px'
                            }),
                            html.Div("Avg Volume", style={'color': '#64748b', 'fontSize': '13px', 'fontWeight': '800', 'textTransform': 'uppercase', 'letterSpacing': '1px', 'marginBottom': '8px'}),
                            html.Div(f"{df['Volume'].mean()/1e6:.1f}M", style={'fontSize': '32px', 'fontWeight': '700', 'color': '#0f172a', 'marginBottom': '6px'}),
                            html.Div("shares/day", style={'color': '#94a3b8', 'fontSize': '13px', 'fontWeight': '600'})
                        ], className='metric-card', style={'flex': '1', 'padding': '20px', 'backgroundColor': '#ffffff', 'borderRadius': '16px', 'margin': '10px', 'boxShadow': '0 8px 20px rgba(15,23,42,0.06)', 'border': '1px solid #e5e7eb', 'minWidth': '220px'}),
                    ], style={'display': 'flex', 'flexWrap': 'wrap', 'justifyContent': 'center'}),

                    # Statistics
                    html.Div([
                        html.H3("Market Statistics", style={'color': '#0f172a', 'marginBottom': '14px', 'fontSize': '20px', 'fontWeight': '900'}),
                        html.Div([
                            html.Div([html.Div("Mean", style={'color': '#64748b', 'fontSize': '12px', 'fontWeight': '800'}), html.Div(f"${df['Close'].mean():.2f}", style={'fontSize': '26px', 'fontWeight': '900', 'color': '#0f172a'})], style={'textAlign': 'center', 'padding': '12px'}),
                            html.Div([html.Div("Median", style={'color': '#64748b', 'fontSize': '12px', 'fontWeight': '800'}), html.Div(f"${df['Close'].median():.2f}", style={'fontSize': '26px', 'fontWeight': '900', 'color': '#0f172a'})], style={'textAlign': 'center', 'padding': '12px'}),
                            html.Div([html.Div("Volatility", style={'color': '#64748b', 'fontSize': '12px', 'fontWeight': '800'}), html.Div(f"${df['Close'].std():.2f}", style={'fontSize': '26px', 'fontWeight': '900', 'color': '#0f172a'})], style={'textAlign': 'center', 'padding': '12px'}),
                            html.Div([html.Div("5Y Low", style={'color': '#64748b', 'fontSize': '12px', 'fontWeight': '800'}), html.Div(f"${df['Close'].min():.2f}", style={'fontSize': '26px', 'fontWeight': '900', 'color': '#ef4444'})], style={'textAlign': 'center', 'padding': '12px'}),
                            html.Div([html.Div("5Y High", style={'color': '#64748b', 'fontSize': '12px', 'fontWeight': '800'}), html.Div(f"${df['Close'].max():.2f}", style={'fontSize': '26px', 'fontWeight': '900', 'color': '#22c55e'})], style={'textAlign': 'center', 'padding': '12px'}),
                        ], style={'display': 'grid', 'gridTemplateColumns': 'repeat(auto-fit, minmax(160px, 1fr))', 'gap': '10px'})
                    ], className='chart-container', style=CARD_STYLE),

                    # Model Performance (train vs test comparison)
                    html.Div([
                        html.H3("Model Performance", style={'color': '#0f172a', 'marginBottom': '14px', 'fontSize': '20px', 'fontWeight': '900'}),
                        html.Div([
                            html.Div([
                                html.Div("Train RMSE", style={'color': '#64748b', 'fontSize': '12px', 'fontWeight': '800'}),
                                html.Div(f"${metrics['train_rmse']:.2f}", style={'fontSize': '24px', 'fontWeight': '900', 'color': '#2563eb'})
                            ], style={'textAlign': 'center', 'padding': '10px'}),
                            html.Div([
                                html.Div("Test RMSE", style={'color': '#64748b', 'fontSize': '12px', 'fontWeight': '800'}),
                                html.Div(f"${metrics['test_rmse']:.2f}", style={'fontSize': '24px', 'fontWeight': '900', 'color': '#1d4ed8'})
                            ], style={'textAlign': 'center', 'padding': '10px'}),
                            html.Div([
                                html.Div("Train MAE", style={'color': '#64748b', 'fontSize': '12px', 'fontWeight': '800'}),
                                html.Div(f"${metrics['train_mae']:.2f}", style={'fontSize': '24px', 'fontWeight': '900', 'color': '#16a34a'})
                            ], style={'textAlign': 'center', 'padding': '10px'}),
                            html.Div([
                                html.Div("Test MAE", style={'color': '#64748b', 'fontSize': '12px', 'fontWeight': '800'}),
                                html.Div(f"${metrics['test_mae']:.2f}", style={'fontSize': '24px', 'fontWeight': '900', 'color': '#15803d'})
                            ], style={'textAlign': 'center', 'padding': '10px'}),
                            html.Div([
                                html.Div("Train R²", style={'color': '#64748b', 'fontSize': '12px', 'fontWeight': '800'}),
                                html.Div(f"{metrics['train_r2']:.4f}", style={'fontSize': '24px', 'fontWeight': '900', 'color': '#7c3aed'})
                            ], style={'textAlign': 'center', 'padding': '10px'}),
                            html.Div([
                                html.Div("Test R²", style={'color': '#64748b', 'fontSize': '12px', 'fontWeight': '800'}),
                                html.Div(f"{metrics['test_r2']:.4f}", style={'fontSize': '24px', 'fontWeight': '900', 'color': '#6d28d9'})
                            ], style={'textAlign': 'center', 'padding': '10px'}),
                            html.Div([
                                html.Div("Final Train Loss", style={'color': '#64748b', 'fontSize': '12px', 'fontWeight': '800'}),
                                html.Div(f"{metrics['final_train_loss']:.4f}", style={'fontSize': '24px', 'fontWeight': '900', 'color': '#f59e0b'})
                            ], style={'textAlign': 'center', 'padding': '10px'}),
                            html.Div([
                                html.Div("Final Validation Loss", style={'color': '#64748b', 'fontSize': '12px', 'fontWeight': '800'}),
                                html.Div(f"{metrics['final_val_loss']:.4f}", style={'fontSize': '24px', 'fontWeight': '900', 'color': '#f97316'})
                            ], style={'textAlign': 'center', 'padding': '10px'}),
                        ], style={'display': 'grid', 'gridTemplateColumns': 'repeat(auto-fit, minmax(170px, 1fr))', 'gap': '6px'}),
                        html.Div(
                            f"Architecture: three-layer LSTM with dropout • Lookback window: {metrics['sequence_length']}-day closing prices • Total trading days used: {len(df)}",
                            style={'textAlign': 'center', 'color': '#475569', 'fontSize': '13px', 'marginTop': '12px', 'padding': '12px', 'backgroundColor': '#f8fafc', 'borderRadius': '12px', 'border': '1px solid rgba(15,23,42,0.06)', 'fontWeight': '700'}
                        ),
                        html.Div(
                            "Interpretation: Train and test scores are close to each other, which suggests that the LSTM generalises "
                            "reasonably well without severe overfitting — an important conclusion for a university-level project.",
                            style={'textAlign': 'center', 'color': '#64748b', 'fontSize': '12px', 'marginTop': '4px'}
                        )
                    ], className='chart-container', style=CARD_STYLE),

                    # Baseline comparison (naive) vs LSTM
                    html.Div([
                        html.H3("Baseline vs LSTM (Test Set)", style={'color': '#0f172a', 'marginBottom': '12px', 'fontSize': '18px', 'fontWeight': '700'}),
                        html.Div([
                            html.Div([
                                html.Div("Naive Baseline RMSE", style={'color': '#6b7280', 'fontSize': '12px', 'fontWeight': '600'}),
                                html.Div(f"${baseline_rmse:.2f}" if baseline_rmse is not None else "N/A", style={'fontSize': '22px', 'fontWeight': '700', 'color': '#111827'})
                            ], style={'flex': '1', 'padding': '10px'}),
                            html.Div([
                                html.Div("Naive Baseline MAE", style={'color': '#6b7280', 'fontSize': '12px', 'fontWeight': '600'}),
                                html.Div(f"${baseline_mae:.2f}" if baseline_mae is not None else "N/A", style={'fontSize': '22px', 'fontWeight': '700', 'color': '#111827'})
                            ], style={'flex': '1', 'padding': '10px'}),
                            html.Div([
                                html.Div("RMSE Improvement vs Baseline", style={'color': '#6b7280', 'fontSize': '12px', 'fontWeight': '600'}),
                                html.Div(
                                    f"{(baseline_rmse - metrics['test_rmse']):.2f}" if baseline_rmse is not None else "N/A",
                                    style={'fontSize': '20px', 'fontWeight': '700', 'color': '#16a34a' if baseline_rmse and (baseline_rmse - metrics['test_rmse']) > 0 else '#b91c1c'}
                                )
                            ], style={'flex': '1', 'padding': '10px'}),
                        ], style={'display': 'flex', 'flexWrap': 'wrap'}),
                        html.Div(
                            "Naive baseline assumes tomorrow’s close equals today’s close. Showing LSTM’s lift over this simple baseline helps demonstrate value in the thesis.",
                            style={'color': '#4b5563', 'fontSize': '13px', 'marginTop': '8px', 'lineHeight': '1.5'}
                        )
                    ], className='chart-container', style=CARD_STYLE),

                    # Residual distribution for baseline
                    html.Div([
                        html.H3("Baseline Residual Distribution (Test Set)", style={'color': '#0f172a', 'marginBottom': '12px', 'fontSize': '18px', 'fontWeight': '700'}),
                        dcc.Graph(
                            config={'displayModeBar': False},
                            figure=go.Figure([
                                go.Box(
                                    y=residuals if residuals.size > 0 else [0],
                                    name='Residuals (Actual - Baseline)',
                                    marker_color='#2563eb',
                                    boxmean=True
                                )
                            ]).update_layout(
                                yaxis_title="Residual ($)",
                                template='plotly_white',
                                height=320,
                                margin=dict(l=40, r=20, t=20, b=40),
                                plot_bgcolor='rgba(249, 250, 251, 0.9)'
                            )
                        ),
                        html.Div(
                            "A tight, centered residual distribution indicates low bias. Wider spread suggests volatility the naive baseline cannot capture.",
                            style={'color': '#4b5563', 'fontSize': '13px', 'marginTop': '6px', 'lineHeight': '1.4'}
                        )
                    ], className='chart-container', style=CARD_STYLE),
                ]),

                dcc.Tab(label='Price & Volume', value='price', id='tab-price', children=[
                    # Price Chart
                    html.Div([
                        html.H3("Price Trends and Moving Averages", style={'color': '#0f172a', 'marginBottom': '14px', 'fontSize': '20px', 'fontWeight': '900'}),
                        dcc.Graph(
                            config={'displayModeBar': True, 'displaylogo': False},
                            figure=go.Figure([
                                go.Scatter(x=last_100_days.index, y=last_100_days['Close'], name='Close Price', line=dict(color='#667eea', width=3), fill='tozeroy', fillcolor='rgba(102, 126, 234, 0.12)'),
                                go.Scatter(x=last_100_days.index, y=last_100_days['MA_50'], name='50-Day MA', line=dict(color='#10b981', width=2.5, dash='dash')),
                                go.Scatter(x=last_100_days.index, y=last_100_days['MA_200'], name='200-Day MA', line=dict(color='#f59e0b', width=2.5, dash='dot'))
                            ]).update_layout(
                                xaxis_title="Date",
                                yaxis_title="Price ($)",
                                hovermode='x unified',
                                template='plotly_white',
                                height=420,
                                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                                plot_bgcolor='rgba(248, 250, 252, 0.55)',
                                margin=dict(l=40, r=20, t=30, b=35)
                            )
                        )
                    ], className='chart-container', style=CARD_STYLE),

                    # Volume
                    html.Div([
                        html.H3("Trading Volume", style={'color': '#0f172a', 'marginBottom': '14px', 'fontSize': '20px', 'fontWeight': '900'}),
                        dcc.Graph(
                            config={'displayModeBar': False},
                            figure=go.Figure([
                                go.Bar(x=last_100_days.index, y=last_100_days['Volume']/1e6)
                            ]).update_layout(
                                xaxis_title="Date",
                                yaxis_title="Volume (M)",
                                hovermode='x',
                                template='plotly_white',
                                height=320,
                                plot_bgcolor='rgba(248, 250, 252, 0.55)',
                                margin=dict(l=40, r=20, t=20, b=35)
                            )
                        )
                    ], className='chart-container', style=CARD_STYLE),
                ]),

                dcc.Tab(label='Indicators', value='indicators', id='tab-indicators', children=[
                    # Bollinger Bands & RSI
                    html.Div([
                        html.Div([
                            html.H3("Bollinger Bands", style={'color': '#0f172a', 'marginBottom': '10px', 'fontSize': '16px', 'fontWeight': '900'}),
                            dcc.Graph(
                                config={'displayModeBar': False},
                                figure=go.Figure([
                                    go.Scatter(x=last_100_days.index, y=last_100_days['BB_Upper'], name='Upper', line=dict(color='rgba(239, 68, 68, 0.5)', width=1.2, dash='dash')),
                                    go.Scatter(x=last_100_days.index, y=last_100_days['BB_Lower'], name='Lower', line=dict(color='rgba(239, 68, 68, 0.5)', width=1.2, dash='dash'), fill='tonexty', fillcolor='rgba(239, 68, 68, 0.07)'),
                                    go.Scatter(x=last_100_days.index, y=last_100_days['BB_Middle'], name='Middle', line=dict(color='#f59e0b', width=1.8)),
                                    go.Scatter(x=last_100_days.index, y=last_100_days['Close'], name='Close', line=dict(color='#667eea', width=2.0))
                                ]).update_layout(hovermode='x unified', template='plotly_white', height=240, margin=dict(l=40, r=15, t=20, b=30), plot_bgcolor='rgba(248, 250, 252, 0.55)')
                            )
                        ], style={'flex': '1', 'marginRight': '10px'}),

                        html.Div([
                            html.H3("RSI Indicator", style={'color': '#0f172a', 'marginBottom': '10px', 'fontSize': '16px', 'fontWeight': '900'}),
                            dcc.Graph(
                                config={'displayModeBar': False},
                                figure=go.Figure([
                                    go.Scatter(x=last_100_days.index, y=last_100_days['RSI'], name='RSI', line=dict(color='#8b5cf6', width=2.0), fill='tozeroy', fillcolor='rgba(139, 92, 246, 0.10)'),
                                    go.Scatter(x=last_100_days.index, y=[70]*len(last_100_days), name='Overbought', line=dict(color='#ef4444', width=1.2, dash='dash')),
                                    go.Scatter(x=last_100_days.index, y=[30]*len(last_100_days), name='Oversold', line=dict(color='#10b981', width=1.2, dash='dash'))
                                ]).update_layout(hovermode='x unified', template='plotly_white', height=240, yaxis_range=[0, 100], margin=dict(l=40, r=15, t=20, b=30), plot_bgcolor='rgba(248, 250, 252, 0.55)')
                            )
                        ], style={'flex': '1', 'marginLeft': '10px'}),
                    ], className='chart-container', style={**CARD_STYLE, 'padding': '18px', 'display': 'flex', 'flexWrap': 'wrap'}),
                ]),

                dcc.Tab(label='Prediction', value='prediction', id='tab-prediction', children=[
                    html.Div([
                        html.H3(
                            "Next-Day Price Prediction",
                            style={'color': '#0f172a', 'marginBottom': '10px', 'fontSize': '20px', 'fontWeight': '700'}
                        ),
                        html.P(
                            "This page focuses only on the LSTM model’s one-step-ahead forecast. "
                            "The model uses the last "
                            f"{metrics['sequence_length']} trading days of closing prices to predict the next day.",
                            style={'color': '#4b5563', 'fontSize': '14px', 'lineHeight': '1.6', 'marginBottom': '14px'}
                        ),
                    ], style={**CARD_STYLE, 'marginTop': '10px'}),

                    html.Div([
                        html.H3(
                            "Recent Closing Prices vs Predicted Next Day",
                            style={'color': '#0f172a', 'marginBottom': '14px', 'fontSize': '18px', 'fontWeight': '700'}
                        ),
                        dcc.Graph(
                            config={'displayModeBar': False},
                            figure=go.Figure([
                                go.Scatter(
                                    x=df.tail(metrics['sequence_length']).index,
                                    y=df.tail(metrics['sequence_length'])['Close'],
                                    name='Recent Close Price',
                                    mode='lines',
                                    line=dict(color='#2563eb', width=2.5)
                                ),
                                go.Scatter(
                                    x=[df.index[-1]],
                                    y=[current_price],
                                    name='Latest Actual Close',
                                    mode='markers',
                                    marker=dict(color='#0f766e', size=10),
                                ),
                                go.Scatter(
                                    x=[df.index[-1] + pd.Timedelta(days=1)],
                                    y=[predicted_price],
                                    name='Predicted Next Close',
                                    mode='markers+text',
                                    marker=dict(color='#b91c1c', size=11),
                                    text=[f"${predicted_price:.2f}"],
                                    textposition="top center",
                                    textfont=dict(color='#b91c1c', size=11)
                                ),
                            ]).update_layout(
                                xaxis_title="Date",
                                yaxis_title="Price ($)",
                                hovermode='x unified',
                                template='plotly_white',
                                height=380,
                                showlegend=True,
                                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                                plot_bgcolor='rgba(249, 250, 251, 0.9)',
                                margin=dict(l=40, r=20, t=30, b=40)
                            )
                        )
                    ], className='chart-container', style=CARD_STYLE),

                    html.Div([
                        html.Div(
                            "Prediction Summary",
                            style={'color': '#0f172a', 'fontWeight': '700', 'fontSize': '15px', 'marginBottom': '8px'}
                        ),
                        html.Div([
                            html.Div([
                                html.Div("Current Closing Price", style={'color': '#6b7280', 'fontSize': '12px', 'fontWeight': '600'}),
                                html.Div(f"${current_price:.2f}", style={'fontSize': '22px', 'fontWeight': '700', 'color': '#111827'})
                            ], style={'flex': '1', 'padding': '8px 12px'}),
                            html.Div([
                                html.Div("Predicted Next-Day Close", style={'color': '#6b7280', 'fontSize': '12px', 'fontWeight': '600'}),
                                html.Div(f"${predicted_price:.2f}", style={'fontSize': '22px', 'fontWeight': '700', 'color': '#111827'})
                            ], style={'flex': '1', 'padding': '8px 12px'}),
                            html.Div([
                                html.Div("Expected Change", style={'color': '#6b7280', 'fontSize': '12px', 'fontWeight': '600'}),
                                html.Div(
                                    f"{'▲' if price_change >= 0 else '▼'} ${abs(price_change):.2f} ({abs(percent_change):.2f}%)",
                                    style={
                                        'fontSize': '20px',
                                        'fontWeight': '700',
                                        'color': '#16a34a' if price_change >= 0 else '#b91c1c'
                                    }
                                )
                            ], style={'flex': '1', 'padding': '8px 12px'}),
                        ], style={'display': 'flex', 'flexWrap': 'wrap'}),

                        html.Div(
                            "Interpretation: Based on the learnt temporal pattern of Apple’s closing prices, the LSTM model "
                            f"expects the next trading day to close at approximately ${predicted_price:.2f}. "
                            "This academic prototype demonstrates how deep learning can capture time‑series structure, "
                            "but predictions should not be used as direct financial advice.",
                            style={
                                'color': '#4b5563',
                                'fontSize': '13px',
                                'marginTop': '14px',
                                'lineHeight': '1.6',
                                'borderTop': '1px solid #e5e7eb',
                                'paddingTop': '10px'
                            }
                        )
                    ], style={**CARD_STYLE, 'marginBottom': '10px'})
                ]),
            ], colors={'border': '#e2e8f0', 'primary': '#2563eb', 'background': '#f8fafc'}, style={'margin': '0 10px', 'fontWeight': '700'})

        ], className="main-area", style={'flex': '1', 'minWidth': '0'})

        ], className="layout-wrap", style={'display': 'flex', 'maxWidth': '1400px', 'margin': '0 auto', 'padding': '0 18px 40px 18px'}),

        # Footer
        html.Div(
            "To update with latest data, run 'train_model.py' again",
            style={'textAlign': 'center', 'color': 'rgba(255,255,255,0.85)', 'padding': '22px', 'fontSize': '13px', 'fontWeight': '600'}
        ),
    ],
    style={'minHeight': '100vh', 'paddingBottom': '30px'}
)

print("✓ Dashboard created successfully!")
print("\n" + "=" * 80)
print("LAUNCHING DASHBOARD...")
print("=" * 80)
print("\nOpen: http://127.0.0.1:8050/")
print("Press Ctrl+C to stop\n" + "=" * 80)

if __name__ == '__main__':
    app.run(debug=True, use_reloader=False)
