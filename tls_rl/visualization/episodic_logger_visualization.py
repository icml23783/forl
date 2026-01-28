import dash
from dash import dcc, html
import pandas as pd
import plotly.express as px
import os
from dash.dependencies import Input, Output
import glob

# Initialize the Dash app
app = dash.Dash(__name__)

# Create the layout
app.layout = html.Div([
    # Title of the dashboard
    html.H1("Episode Reward Dashboard"),

    # Input for the log directory
    html.Label("Enter Log Directory Path:"),
    dcc.Input(
        id='log-dir-input',
        type='text',
        value='path_to_your_log_directory',  # Default value
        style={'width': '100%', 'padding': '10px'}
    ),

    # Filter for selecting multiple runs
    html.Label("Select Runs to Compare:"),
    dcc.Dropdown(
        id='run-selector',
        options=[],
        multi=True,
        placeholder="Select runs to compare",
        style={'width': '100%', 'padding': '10px'}
    ),

    # Filters for v2x_penetration and begin_time using sliders
    html.Label("Filter by Min v2x Penetration:"),
    dcc.Slider(
        id='min-v2x-pen-slider',
        min=0,
        max=1,
        step=0.1,
        value=0,
        marks={i: str(i) for i in range(0, 11)},
        tooltip={"placement": "bottom", "always_visible": True}
    ),

    html.Label("Filter by Max v2x Penetration:"),
    dcc.Slider(
        id='max-v2x-pen-slider',
        min=0,
        max=1,
        step=0.1,
        value=1,
        marks={i: str(i) for i in range(0, 11)},
        tooltip={"placement": "bottom", "always_visible": True}
    ),

    html.Label("Filter by Min Begin Time:"),
    dcc.Slider(
        id='min-begin-time-slider',
        min=0,
        max=43200,
        step=100,
        value=0,
        marks={i: str(i) for i in range(0, 101, 10)},
        tooltip={"placement": "bottom", "always_visible": True}
    ),

    html.Label("Filter by Max Begin Time:"),
    dcc.Slider(
        id='max-begin-time-slider',
        min=0,
        max=43200,
        step=100,
        value=43200,
        marks={i: str(i) for i in range(0, 101, 10)},
        tooltip={"placement": "bottom", "always_visible": True}
    ),

    html.Label("Filter by Max vehicles in episode:"),
    dcc.Slider(
        id='max-vehicles-slider',
        min=0,
        max=5000,
        step=100,
        value=5000,
        marks={i: str(i) for i in range(0, 1001, 100)},
        tooltip={"placement": "bottom", "always_visible": True}
    ),

    html.Label("Filter by Min vehicles in episode:"),
    dcc.Slider(
        id='min-vehicles-slider',
        min=0,
        max=5000,
        step=100,
        value=0,
        marks={i: str(i) for i in range(0, 1001, 100)},
        tooltip={"placement": "bottom", "always_visible": True}
    ),

    # Graph for plotting episode reward
    dcc.Graph(id='episode-reward-graph')
])

# Callback to update the dropdown options when log directory is changed
@app.callback(
    Output('run-selector', 'options'),
    Input('log-dir-input', 'value')
)
def update_run_selector(log_dir):
    if not os.path.exists(log_dir):
        return []
    
    # Get all CSV files in the directory
    csv_files = glob.glob(os.path.join(log_dir, 'episode_logger*.csv'))
    # Extract the base name of each file for the dropdown
    run_names = [{'label': os.path.basename(file), 'value': file} for file in csv_files]
    return run_names

# Callback to update the graph based on filter values
@app.callback(
    Output('episode-reward-graph', 'figure'),
    [Input('min-v2x-pen-slider', 'value'),
     Input('max-v2x-pen-slider', 'value'),
     Input('min-begin-time-slider', 'value'),
     Input('max-begin-time-slider', 'value'),
     Input('max-vehicles-slider', 'value'),
        Input('min-vehicles-slider', 'value'),
     Input('run-selector', 'value')]
)
def update_graph(min_v2x, max_v2x, min_begin_time, max_begin_time, max_vehicles, min_vehicles, selected_runs):
    if not selected_runs:
        return {}

    # Concatenate the data from all selected runs
    filtered_df = pd.DataFrame()

    for run in selected_runs:
        df = pd.read_csv(run)
        
        # Filter the dataframe based on the selected ranges
        run_filtered_df = df[
            (df['v2x_penetration'] >= min_v2x) & 
            (df['v2x_penetration'] <= max_v2x) &
            (df['begin_time'] >= min_begin_time) & 
            (df['begin_time'] <= max_begin_time) &
            (df['num_vehicles'] >= min_vehicles) &
            (df['num_vehicles'] <= max_vehicles)
        ]
        run_filtered_df['run_name'] = os.path.basename(run)  # Add the run name for comparison
        filtered_df = pd.concat([filtered_df, run_filtered_df])

    # Create a Plotly figure, using index as the x-axis
    fig = px.scatter(filtered_df, x=filtered_df.index, y='episode_reward', color='run_name',
                     title="Episode Reward vs Index",
                     labels={'index': 'Index', 'episode_reward': 'Episode Reward'},
                     hover_data=['num_vehicles', 'begin_time', 'v2x_penetration'])
    
    return fig

# Run the app
if __name__ == '__main__':
    app.run_server(debug=True)
