
import pandas as pd 
import geopandas as gpd
import numpy as np

import folium
from folium import GeoJson
import contextily as ctx
from shapely.geometry import box
import matplotlib.pyplot as plt
from damagescanner import DamageScanner
from scipy.interpolate import interp1d
import networkx as nx
from geopy.distance import geodesic
import re
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np


# A function to create an interactive map of nodes and edges html
def network_plotter_interactive(nodes, edges):
    
    # Created by Claude

    # --- Color maps ---
    edge_colors = {
        "roads": "#E74C3C",
        "synthetic": 'grey'
    }
    node_colors = {
        "ports": "red",
        "terminals": "black",
        "synthetic": 'grey',
        'nuts': 'blue'
    }
    

    # --- Base map centered on your data ---
    center = edges.to_crs("EPSG:4326").geometry.union_all().centroid

    fig = folium.Figure(width= 600, height = 450)
    m = folium.Map(location=[center.y, center.x], zoom_start=5, tiles=None).add_to(fig)

    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri &mdash; Esri, HERE, Garmin, &copy; OpenStreetMap contributors",
        name="Esri Gray",
        control=False
    ).add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
        attr="Esri",
        name="Labels",
        overlay=True,
        control=False
    ).add_to(m)
    
    # --- Plot edges ---
    for etype, group in edges.groupby("type"):
        color = edge_colors.get(etype, "grey")
        GeoJson(
            data=group.to_crs("EPSG:4326").reset_index().__geo_interface__,
            name=etype,
            style_function=lambda f, c=color: {
                "color": c,
                "weight": 1.5,
                "opacity": 0.8
            },
            tooltip=folium.GeoJsonTooltip(fields=["type", 'index'], aliases=["Type:", 'Index:'])
        ).add_to(m)
    
    # --- Plot nodes ---
    for ntype, group in nodes.groupby("type"):
        color = node_colors.get(ntype, "grey")
        radius = 2 if ntype == "synthetic" else 4  
        
        GeoJson(
            data=group.to_crs("EPSG:4326").reset_index().__geo_interface__,
            name=ntype,
            marker=folium.CircleMarker(
                radius=radius,
                fill=True,
                fill_color=color,
                fill_opacity=0.8,
                color=color,
                weight=1
            ),
            tooltip=folium.GeoJsonTooltip(fields=["type", 'index'], aliases=["Type:",'Index:'])
        ).add_to(m)
    
    # --- Single combined legend ---
    legend_html = """
    <div style="position: fixed; bottom: 40px; left: 40px; z-index: 1000;
                background-color: white; padding: 12px 16px; border-radius: 8px;
                border: 1px solid #ccc; font-size: 13px; line-height: 1.8;">
        <b>Legend</b><br>
        <hr style="margin:4px 0">
        <i>Edges</i><br>
        {% for label, color in edge_colors.items() %}
        <span style="display:inline-block;width:30px;height:3px;
                     background:{{ color }};margin-right:6px;vertical-align:middle;"></span>
        {{ label }}<br>
        {% endfor %}
        <i>Nodes</i><br>
        {% for label, color in node_colors.items() %}
        <span style="display:inline-block;width:10px;height:10px;border-radius:50%;
                     background:{{ color }};margin-right:6px;vertical-align:middle;"></span>
        {{ label }}<br>
        {% endfor %}
    </div>
    """
    
    # Build legend as plain HTML (no Jinja)
    edge_legend = "".join(
        f'<span style="display:inline-block;width:30px;height:3px;background:{c};'
        f'margin-right:6px;vertical-align:middle;"></span>{l}<br>'
        for l, c in edge_colors.items()
    )
    node_legend = "".join(
        f'<span style="display:inline-block;width:10px;height:10px;border-radius:50%;'
        f'background:{c};margin-right:6px;vertical-align:middle;"></span>{l}<br>'
        for l, c in node_colors.items()
    )
    
    legend_html = f"""
    <div id="legend" style="position:fixed; bottom:20px; left:20px; z-index:9999;
        background:white; padding:10px; border-radius:6px; border:1px solid #ccc; font-size:12px;">
        <b>Legend</b><hr style="margin:4px 0">
        <i>Edges</i><br>{edge_legend}
        <i>Nodes</i><br>{node_legend}
    </div>
    <script>
        window.onload = function() {{
            var legend = document.getElementById("legend");
            document.querySelector(".folium-map").appendChild(legend);
        }};
    </script>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    
    # --- Layer control (toggle layers on/off) ---
    folium.LayerControl(collapsed=False).add_to(m)
    
    return m


def plot_flood(flood_map, nodes, edges):
    
    # --- Esri gray basemap + labels ---
    esri_gray = ctx.providers.Esri.WorldGrayCanvas
    esri_labels = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}"
    
    # --- Put everything in the flood map's CRS ---
    crs = flood_map.rio.crs
    edges_p = edges.to_crs(crs)
    nodes_p = nodes.to_crs(crs)
    
    # Zoom box (lon/lat), converted to the map's CRS
    zoom = gpd.GeoSeries([box(4.9, 50.4, 5.3, 50.6)], crs="EPSG:4326").to_crs(crs)
    xmin, ymin, xmax, ymax = zoom.total_bounds
    
    # --- Positions to play with: [left, bottom, width, height], relative to the main map ---
    cbar_pos  = [0.25, -0.12, 0.50, 0.03]   # colorbar below the map
    inset_pos = [0.65,  0.075, 0.33, 0.33]   # inset, top right
    
    # --- Main map ---
    fig, ax = plt.subplots(figsize=(12, 8))
    
    flood = flood_map.squeeze()
    im = flood.where(flood > 0).plot(ax=ax, cmap="Blues", vmin=0, vmax=5, add_colorbar=False, zorder=2)
    edges_p.plot(ax=ax, color="red", linewidth=0.8, zorder=3)
    nodes_p.plot(ax=ax, color="black", markersize=5, zorder=4)
    
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    
    ctx.add_basemap(ax, crs=crs, source=esri_gray, attribution=False, zorder=0)
    ctx.add_basemap(ax, crs=crs, source=esri_labels, attribution=False, zorder=1)
    
    ax.set_title("")
    ax.set_xticks([])
    ax.set_yticks([])
    
    # --- Colorbar ---
    cax = ax.inset_axes(cbar_pos)
    fig.colorbar(im, cax=cax, orientation="horizontal", label="Flood depth (m)")
    
    # --- Inset: whole corridor with zoom box ---
    axins = ax.inset_axes(inset_pos)
    edges_p.plot(ax=axins, color="black", linewidth=0.5, zorder=2)
    zoom.boundary.plot(ax=axins, color="red", linewidth=1.5, zorder=3)
    ctx.add_basemap(axins, crs=crs, source=esri_gray, attribution=False, zorder=0)
    axins.set_xticks([])
    axins.set_yticks([])
    
    plt.show()



# Damage analysis
def use_damage_scanner(hazard, curves, maxdam, edges, max_recovery_duration):

    # Damage scanner inputs

    # Exposre
    feature_data = edges
    feature_data['object_type'] = feature_data['type']   # just damage scanner things

    # Initialising damage scanner
    scanner = DamageScanner(hazard, feature_data, curves, maxdam)
    
    # Calculating damages using damagescanner
    results = scanner.calculate(disable_progress=True)

    # Estimate damage ratio for the segment
    for i in range(len(results)):

        if results.loc[i, 'damage'] == 0:
            
            # Equivalent damage length
            results.loc[i, 'eq_damage_length']  = 0
            results.loc[i, 'exposed']  = 0
            
        else:
            # Initialising a temporay df to estimate damage ratio
            df_temp = pd.DataFrame(columns = ['coverage', 'flood_depth', 'damage_ratio'])
    
            # Adding coverage nad flood depth values from damage scanner results
            df_temp['coverage'] = results.loc[i, 'coverage']
            df_temp['flood_depth'] = results.loc[i,  'values']
    
            # Type of infrastructure to look into
            type_infra =  results.loc[i, 'type']
    
            # Filtering only positive flood depth for faster computation
            df_temp = df_temp[df_temp["flood_depth"] > 0].reset_index(drop = True)
    
            # Creating an interporalton function
            f = interp1d( curves["depth"],curves[type_infra], kind="linear", fill_value="extrapolate" )
    
            # Estimating damage ratio
            df_temp["damage_ratio"] = f(df_temp["flood_depth"])
    
            # # Calculating weighted damage ratio of the damged segments
            df_temp['eq_damage_length'] = df_temp['coverage'] * df_temp['damage_ratio']

            # Exposed length
            df_temp['exposed'] = df_temp['coverage'] * np.where(df_temp['damage_ratio'] > 0, 1, 0)
            
            # Equivalent damage length
            # This is the conversion of total flooded length to the equaivalent length of complete damage
            results.loc[i, 'eq_damage_length'] = df_temp['eq_damage_length'].sum().sum()
            results.loc[i, 'exposed'] = df_temp['exposed'].sum().sum()
            
    
    # Recovery time of the event
    recovery_time = (max_recovery_duration/np.log10(2))*np.log10((results.loc[:, 'eq_damage_length'].sum()/1000)+1)

    # New edges
    edge_new = edges.copy() 

    # Index of the edges that have recovered
    indices = results.index[results['eq_damage_length'] <= 0 ]

    # Active / available edges for transportation 
    edges_new = edge_new.loc[indices]
    
    return results, recovery_time, edges_new


# A function to create a network grpah given a set of nodes and edges
def create_network_graph(nodes, edges):

    # Converting the crs from EPSG:4326 to EPSG:3035
    nodes = nodes.to_crs(3035)
    edges = edges.to_crs(3035)

    # Distance in km
    edges["distance_km"] = edges.geometry.length/1000

    G = nx.Graph()

    # Adding nodes to the network grpah
    for node_id, row in nodes.iterrows():
        G.add_node(
            node_id,
            x=row.geometry.x,
            y=row.geometry.y,
            ntype=row["type"],
            NUTS=row["NUTS_ID"]
        )
        
    # Add edges to the network graph
    for idx, row in edges.iterrows():
        G.add_edge(
            row["from_id"],
            row["to_id"],
            weight=row["distance_km"],
            etype = row['type']
        )

    return G


# A function to estimate the distance b/w regions in the baseline 

def estimate_dist_roads_base(transport_nodes, transport_edges, regions):

    # Creating a copy of the nodes dataframe
    transport_nodes_roads = transport_nodes.copy()

    mask = transport_nodes_roads['type'] == 'ports'
    transport_nodes_roads.loc[mask, 'NUTS_ID'] = transport_nodes_roads.loc[mask, 'NUTS_ID'].str.replace(r'^ports_(\d+)$', r'port\1', regex=True)

    # Removing rails from the network
    transport_edges_roads = transport_edges[transport_edges["type"] != "rails"]

    G_road = create_network_graph(transport_nodes_roads, transport_edges_roads)

    # A dataframe for storing regional pair of distances
    dist_matrix = pd.DataFrame(index = regions, columns = regions)

    for r1 in regions:
        for r2 in regions:

            
            node_a = transport_nodes_roads.index[transport_nodes_roads["NUTS_ID"] == r1].values[0]
            node_b = transport_nodes_roads.index[transport_nodes_roads["NUTS_ID"] == r2].values[0]
            
            # Distance via the freight network
            dist1 = nx.shortest_path_length(G_road, source=node_a, target=node_b, weight="weight")
            
            # In the baseline, the netowk is fully connectec
            dist_matrix.loc[r1, r2] = dist1
    
    return dist_matrix


def estimate_dist_roads_disrupt(transport_nodes, transport_edges, regions, log_costs, distance_base):

    # Creating a copy of the nodes dataframe
    transport_nodes_roads = transport_nodes.copy()

    mask = transport_nodes_roads['type'] == 'ports'
    transport_nodes_roads.loc[mask, 'NUTS_ID'] = transport_nodes_roads.loc[mask, 'NUTS_ID'].str.replace(r'^ports_(\d+)$', r'port\1', regex=True)

    # Removing rails from the network
    transport_edges_roads = transport_edges[transport_edges["type"] != "rails"]

    G_road = create_network_graph(transport_nodes_roads, transport_edges_roads)

    # A dataframe for storing regional pair of distances
    dist_matrix = pd.DataFrame(index = regions, columns = regions)

    # A list to store non-accessible pairs
    no_path = 'no_shortages'

    for r1 in regions:
        for r2 in regions:

            node_a = transport_nodes_roads.index[transport_nodes_roads["NUTS_ID"] == r1].values[0]
            node_b = transport_nodes_roads.index[transport_nodes_roads["NUTS_ID"] == r2].values[0]
            
            try:

                # If a path exists then the distance is the minimum of shortest path from the network or the penalty path
                # This was added to avoid some routes going to ROE node and coming back

                # Distance via the freight network
                dist1 = nx.shortest_path_length(G_road, source=node_a, target=node_b, weight="weight")
                dist_matrix.loc[r1, r2] = dist1

            except nx.NetworkXNoPath:
                

                # If no path exists then distance is purely the penalty cost
                dist_matrix.loc[r1, r2] = distance_base.loc[r1,r2] + (log_costs.loc[3, 'Value']*((log_costs.loc[1, 'Value']/log_costs.loc[0, 'Value'])))
                no_path = 'shortages_observed'
                
    return dist_matrix, no_path


def create_regional_cost( coi, nuts, io, df_disimp, df_xdis, 
                         df_transport_cost, df_xbase, df_vacoeff, baseline_cost_df, penalty_df):

    # # Reading results
    # # Output after disruption
    # df_xdis = pd.read_parquet(f'df_xdis_{op_factor_array[i]:.3f}.parquet')
    
    # # Baseline output
    # df_xbase = pd.read_parquet(f'df_xbase_{op_factor_array[i]:.3f}.parquet')
    
    # # va coefficient
    # df_vacoeff = pd.read_parquet(f'df_vacoeff_{op_factor_array[i]:.3f}.parquet')
    
    # # transprot cost 
    # df_transport_cost = pd.read_parquet(f'df_transport_cost_{op_factor_array[i]:.3f}.parquet')
    
    # # Baseline transport cost
    # baseline_cost_df = pd.read_parquet(f'baseline_cost_df_{op_factor_array[i]:.3f}.parquet')
    
    # # Imports
    # df_disimp = pd.read_parquet(f'df_disimp_{op_factor_array[i]:.3f}.parquet')
    
    # # Penalty
    # penalty_df = pd.read_parquet(f'penalty_df_{op_factor_array[i]:.3f}.parquet')

    # VA lost or gained
    df1 = (df_xbase*df_vacoeff - df_xdis*df_vacoeff)/365
    df1.sort_values(by = 'value', ascending = False)
    df1_grouped = df1.groupby(level=0).sum()

    # Logistical cost difference
    # Logistical cost of additional trade is put on the the importing region
    df2 = (df_transport_cost - baseline_cost_df)/(365*10**6)
    df2.sort_values(by = 'value', ascending = False)
    df2_grouped = df2.groupby(level=0).sum()
    
    # Network swtiching cost
    df3 = (df_disimp*penalty_df)/365
    
    # Network switch cost on the exporting region
    df3_grouped = df3.groupby(level=0).sum()

    # Baseline distances
    # All the region NUTS, ports and ROE
    regions_all = list(io.index.get_level_values(0).unique())[:-1]

    # # NUTS-2 regions within the country
    regions_coi = [r for r in regions_all if r.startswith(tuple(coi))]
    
    
    nuts_nuts2_coi = nuts[nuts.NUTS_ID.isin(regions_coi)]
    nuts_nuts2_coi = nuts_nuts2_coi[['NUTS_ID', 'geometry']]
    nuts_nuts2_coi = nuts_nuts2_coi.set_index('NUTS_ID')

    nuts_nuts2_coi['va_change'] = df1_grouped['value']
    nuts_nuts2_coi['transport_change'] = df2_grouped['value']
    nuts_nuts2_coi['network_cost']     = df3_grouped['value']

    nuts_nuts2_coi['total_cost'] = nuts_nuts2_coi['va_change'] + nuts_nuts2_coi['transport_change'] + nuts_nuts2_coi['network_cost'] 

    return nuts_nuts2_coi


def regional_plots(gdfs, loss_df):
    # ----------------------------------------------------------------------
    # Inputs
    # ----------------------------------------------------------------------

    scenario_names = ['Rigid', 'Moderate', 'Flexible']

    variables = ['va_change', 'transport_change', 'network_cost', 'total_cost']

    # vmin/vmax per column -- edit these to change the scale of any column
    vlimits = {
        'va_change': (-0.5, 0.5),
        'transport_change': (-0.1, 0.1),
        'network_cost': (0, 0.1),
        'total_cost': (-0.5, 0.5),
    }

    # colorbar label per column -- edit these to change what's printed under each colorbar
    cbar_labels = {
        'va_change': 'Value Added loss (m€/day)',
        'transport_change': 'Δ Transport (m€/day)',
        'network_cost': 'Δ Network (m€/day)',
        'total_cost': 'Total loss (m€/day)',
    }

    # colormap per column -- edit these individually
    cmaps = {
        'va_change': 'BrBG_r',
        'transport_change': 'BrBG_r',
        'network_cost': 'bone_r',   
        'total_cost': 'BrBG_r',
    }

    # ----------------------------------------------------------------------
    # Figure layout: 3 data rows + 1 thin colorbar row, 1 label column + 4 data columns
    # ----------------------------------------------------------------------
    n_rows, n_cols = 3, 4

    plt.close('all')  # avoid stacking old colorbars/axes if this cell is re-run
    fig = plt.figure(figsize=(4 * n_cols, 4 * n_rows))
    gs = fig.add_gridspec(
        n_rows + 1, n_cols + 1,
        width_ratios=[0.08] + [1] * n_cols,
        height_ratios=[1] * n_rows + [0.05],
        hspace=0.08, wspace=0.08,
    )

    data_axes = np.empty((n_rows, n_cols), dtype=object)
    label_axes = np.empty(n_rows, dtype=object)
    cbar_axes = np.empty(n_cols, dtype=object)

    for row in range(n_rows):
        label_axes[row] = fig.add_subplot(gs[row, 0])

    for col in range(n_cols):
        # nested gridspec: 3 slots (margin, colorbar, margin) so the colorbar
        # itself is 2/3 the column width and centered, with no extra axis left behind
        sub_gs = gs[n_rows, col + 1].subgridspec(1, 3, width_ratios=[1, 4, 1])
        cbar_axes[col] = fig.add_subplot(sub_gs[0, 1])

    # ----------------------------------------------------------------------
    # Plot each scenario (row) x variable (column)
    # ----------------------------------------------------------------------

    i = 0

    for row, (gdf, scenario) in enumerate(zip(gdfs, scenario_names)):
        for col, var in enumerate(variables):
            ax = fig.add_subplot(gs[row, col + 1])
            data_axes[row, col] = ax

            vmin, vmax = vlimits[var]
            gdf.plot(
                column=var,
                cmap=cmaps[var],
                vmin=vmin,
                vmax=vmax,
                ax=ax,
                edgecolor='black',
                linewidth=0.1,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel('')
            ax.set_ylabel('')
            for spine in ax.spines.values():
                spine.set_visible(False)


        # rotated scenario label in the left-hand label column
        
        label_ax = label_axes[row]
        label_ax.axis('off')
        z_value = loss_df.loc[i, "loss"]
        
        label_text = (
            f"$\\mathbf{{{scenario}}}$\n\n"
            f"$\\mathit{{Z}}$ = {z_value:.4f} (m\u20ac/day)"
        )
        label_ax.text(
            0.5, 0.5, label_text,
            rotation=90, ha='center', va='center',
            fontsize=14,
            transform=label_ax.transAxes,
        )
        
        i += 1


    # ----------------------------------------------------------------------
    # One shared horizontal colorbar per column, placed below the grid
    # ----------------------------------------------------------------------
    for col, var in enumerate(variables):
        vmin, vmax = vlimits[var]
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
        sm = plt.cm.ScalarMappable(cmap=cmaps[var], norm=norm)
        sm.set_array([])

        cbar = fig.colorbar(sm, cax=cbar_axes[col], orientation='horizontal')
        cbar.set_ticks(np.linspace(vmin, vmax, 5))
        cbar.set_label(cbar_labels[var], fontsize=14)
        cbar.ax.tick_params(labelsize=12)

# plt.savefig('Subs