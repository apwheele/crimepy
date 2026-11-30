'''
Pmedian for districting
with workload equality constraints

or

site selection.

Also fair camera siting (a maximal cover with a cap on who lives near the
cameras) and coordinated drone search paths over a probability surface.
'''


import networkx as nx
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from matplotlib.colors import to_hex, to_rgb
import geopandas as gpd
import pandas as pd
import numpy as np
from pyproj import Transformer
import warnings
from sklearn.neighbors import KDTree
from sklearn import linear_model
import numpy as np

from ._optional import optional_dependency

warnings.filterwarnings('ignore')

# Imported on first use so `import crimepy.pmed` works without the extras.
# Notebooks still read `pmed.pulp` and `pmed.av_solv`.
pulp = optional_dependency(
    "pulp", "opt", "Patrol districting and site selection",
)
ox = optional_dependency(
    "osmnx", "network", "Street-network distances",
)
lp = optional_dependency(
    "libpysal", "opt", "Area contiguity for patrol districts",
)


def _pulp_var(problem, name, lowBound=None, upBound=None, cat="Continuous"):
    """One decision variable. PuLP 4 creates variables on the problem."""
    if hasattr(problem, "add_variable"):
        return problem.add_variable(name, lowBound=lowBound, upBound=upBound, cat=cat)
    return pulp.LpVariable(name, lowBound=lowBound, upBound=upBound, cat=cat)


def _pulp_var_dicts(problem, name, indices, lowBound=None, upBound=None, cat="Continuous"):
    """Flat dict of variables keyed by `indices`, including a list of pairs.

    A tuple of index sets would nest the dict on PuLP 4. Pass one sequence.
    """
    if hasattr(problem, "add_variable_dicts"):
        return problem.add_variable_dicts(
            name, indices, lowBound=lowBound, upBound=upBound, cat=cat,
        )
    return pulp.LpVariable.dicts(
        name, indices, lowBound=lowBound, upBound=upBound, cat=cat,
    )


def _solve_problem(problem, solver=None):
    """Return (status_name, has_solution) on PuLP 3 and PuLP 4.

    PuLP 4's solve() returns stats and no longer sets problem.status.
    A feasible stop at a limit is "Optimal" on PuLP 3 and a limit status
    with has_solution on PuLP 4. The status name stays the solver's own word.
    """
    stats = problem.solve() if solver is None else problem.solve(solver)
    status_name = getattr(stats, "status_str", None)
    has_solution = getattr(stats, "has_solution", None)
    if status_name is None:
        status_name = pulp.LpStatus[problem.status]
    if has_solution is None:
        has_solution = status_name == "Optimal"
    return status_name, bool(has_solution)

# Calculating network distances, help via Claude
# need to create checkpoints and save to disk
def calculate_network_distances(df,distance_type,poly_df,buffer_distance):
    """
    Calculate network distances and drive times between coordinate pairs using OSMnx.
    
    Parameters:
    df: DataFrame with columns ID1, ID2, Distance, X1, Y1, X2, Y2
    distance_type: string, either 'travel_distance' or 'travel_time'
    poly_df: geopandas dataframe that gives the area to download street areas
    buffer_distance: float, distance to buffer the poly_df boundary to get dangles
    
    Returns:
    DataFrame with added columns for network distance and drive time
    """
    # Getting crs from the polygon
    coordinate_system = poly_df.crs.to_string()    
    
    # Make a copy of the dataframe
    result_df = df.copy()
    
    # If coordinates are not in lat/lon, convert them
    if coordinate_system != 'epsg:4326':
        transformer = Transformer.from_crs(coordinate_system, 'epsg:4326', always_xy=True)
        
        # Transform coordinates
        lon1_list, lat1_list = transformer.transform(df['X1'].values, df['Y1'].values)
        lon2_list, lat2_list = transformer.transform(df['X2'].values, df['Y2'].values)
        
        # Add transformed coordinates to dataframe
        result_df['lon1'] = lon1_list
        result_df['lat1'] = lat1_list
        result_df['lon2'] = lon2_list
        result_df['lat2'] = lat2_list
    else:
        # Assume X1,Y1,X2,Y2 are already lon,lat
        result_df['lon1'] = df['X1']
        result_df['lat1'] = df['Y1'] 
        result_df['lon2'] = df['X2']
        result_df['lat2'] = df['Y2']
    
    # Download road network from polygon
    poly_df2 = poly_df.copy()
    poly_df2['Const'] = 1
    poly_df2 = poly_df2[['Const','geometry']].dissolve(by='Const',aggfunc='sum')
    poly_df2['geometry'] = poly_df2['geometry'].buffer(buffer_distance)
    if coordinate_system != 'EPSG:4326':
        poly_df2 = poly_df2.to_crs('EPSG:4326')
    polygon = poly_df2.geometry.iloc[0]
    print("Downloading road network from OpenStreetMap...")
    try:
        # Download driving network with a buffer around the bounding box
        G = ox.graph_from_polygon(
                polygon,
                network_type='drive',
                simplify=True,
                retain_all=False
            )
        
        # Add speed and travel time attributes
        G = ox.add_edge_speeds(G)
        G = ox.add_edge_travel_times(G)
        
        print(f"Network downloaded: {len(G.nodes)} nodes, {len(G.edges)} edges")
        
    except Exception as e:
        print(f"Error downloading network: {e}")
        return result_df
    
    # Initialize result columns
    result_df['network_distance'] = np.nan
    result_df['route_found'] = False
    
    # Calculate network distance and drive time for each pair
    tot_size = result_df.shape[0]
    if tot_size > 5000:
        check_size = 1000
    elif tot_size > 1000:
        check_size = 100
    else:
        check_size = 10
    print(f"Calculating {tot_size} routes")
    tot_bad = 0
    tot_good = 0
    tot_n = 0
    for idx, row in result_df.iterrows():
        tot_n += 1
        if tot_n == 100:
            if tot_bad == 100:
                print('First 100 attempts are bad, exiting out of solution')
                return None
        try:
            # Find nearest network nodes to origin and destination
            orig_node = ox.nearest_nodes(G, row['lon1'], row['lat1'])
            dest_node = ox.nearest_nodes(G, row['lon2'], row['lat2'])
            
            # Calculate shortest path by distance
            try:
                if distance_type == 'travel_distance':
                    route_distance = nx.shortest_path(G, orig_node, dest_node, weight='length')
                    # Sum up the edge lengths
                    total_distance = sum([G[route_distance[i]][route_distance[i+1]][0]['length'] 
                                         for i in range(len(route_distance)-1)])
                    result_df.at[idx, 'network_distance'] = total_distance
                    result_df.at[idx, 'route_found'] = True
                    tot_good += 1
                elif distance_type == 'travel_time':
                    route_time = nx.shortest_path(G, orig_node, dest_node, weight='travel_time')
                    # Sum up the edge travel times
                    total_time = sum([G[route_time[i]][route_time[i+1]][0]['travel_time'] 
                                    for i in range(len(route_time)-1)])
                    result_df.at[idx, 'network_distance'] = total_time / 60  # Convert to minutes
                    result_df.at[idx, 'route_found'] = True
                    tot_good += 1
            except nx.NetworkXNoPath:
                if tot_bad < 5:
                    print(f"No route found for row {idx} (distance)")
                elif tot_bad < 100:
                    if tot_bad % 10 == 0:
                        print(f"Total routes not found {tot_bad}")
                else:
                    if tot_bad % 100 == 0:
                        print(f"Total routes not found {tot_bad}")
                tot_bad += 1
                continue
            
        except Exception as e:
            print(f"Error processing row {idx}: {e}")
            continue
        
        # Progress indicator
        if (idx + 1) % check_size == 0:
            print(f"Processed {idx + 1}/{len(result_df)} routes")
    
    # Summary statistics
    successful_routes = result_df['route_found'].sum()
    print(f"\nSummary:")
    
    if successful_routes > 0:
        print(f"Successfully calculated routes: {successful_routes}/{len(result_df)}")
    
    return result_df

def prep_dicts(gdf,id_field,calls_field):
    """
    Prepare the data (minus the distance matrix) for the p-median model
    
    gdf -- geopandas dataframe, should be projected
    id_field -- unique identifier field
    
    returns list of areas, continuity dictionary (Rook), and calls dictionary
    """
    cr = gdf[[id_field,calls_field,'geometry']].copy()
    cr.set_index(id_field,inplace=True)
    gdf_neighbors = lp.weights.Rook.from_dataframe(cr,use_index=True)
    gdf_adj_list = gdf_neighbors.to_adjlist(drop_islands=True)
    # identify missing locations
    # loop over focal, turn into dictionary
    cont_dict = {}
    for f in cr.index:
        li = gdf_adj_list[gdf_adj_list['focal'] == f]['neighbor'].tolist()
        if len(li) == 0:
            print(f'WARNING: focal area {f} does not have any neighbors')
        cont_dict[f] = li
    # call dict
    call_dict = cr[calls_field].to_dict()
    # areas
    areas = cr.index.tolist()
    return areas, cont_dict, call_dict


# This returns the euclidean distance matrix between two matrices
def get_euclid_distance(d1,d2,limit,d1xy=['x','y'],d2xy=['x','y']):
    """
    Calculate pairwise Euclidean distances between two sets of points using KD-tree.

    d1 : pandas.DataFrame
        First DataFrame with coordinate columns
    d2 : pandas.DataFrame
        Second DataFrame with coordinate columns
    limit : float
        Maximum distance threshold; only pairs within this distance are returned
    d1xy : list, default ['x','y']
        Column names for x,y coordinates in d1
    d2xy : list, default ['x','y']
        Column names for x,y coordinates in d2

    Returns
    -------
    pandas.DataFrame
        DataFrame with columns ['d1','d2','dist'] containing index pairs and distances
    """
    d1n = d1[d1xy].values
    d2n = d2[d2xy].values
    # makes the larger matrix the tree and the smaller the search
    if d1.shape[0] > d2.shape[0]:
        tree = KDTree(d1n)
        idx, dis = tree.query_radius(d2n,r=limit,return_distance=True)
        tdo, tso = 'd1', 'd2'
    else:
        tree = KDTree(d2n)
        idx, dis = tree.query_radius(d1n,r=limit,return_distance=True)
        tdo, tso = 'd2', 'd1'
    res_pairs = []
    for i in range(idx.shape[0]):
        sl = idx[i]
        il = np.repeat(i,sl.shape[0])
        dl = dis[i]
        res_pairs.append(np.vstack([sl,il,dl]).T)
    res_pairs = pd.DataFrame(np.concatenate(res_pairs),columns=[tdo,tso,'dist'])
    return res_pairs[['d1','d2','dist']]

# This returns a network distance matrix for a file against itself
def get_distance(gdf,id_field,limit,buffer_distance,distance_type='travel_time',prior_df=None):
    """
    Calculate network distances between area centroids using OpenStreetMap.

    Computes shortest path distances (or travel times) between all pairs of
    polygon centroids within a distance threshold. Uses linear regression
    to impute missing network distances based on Euclidean distance.

    gdf : geopandas.GeoDataFrame
        GeoDataFrame with polygons (should be in a projected CRS)
    id_field : str
        Column name for unique area identifier
    limit : float
        Maximum Euclidean distance to compute network distance for
    buffer_distance : float
        Buffer around polygon boundaries for downloading street network
    distance_type : str, default 'travel_time'
        Either 'travel_time' (minutes) or 'travel_distance' (meters)
    prior_df : pandas.DataFrame, optional
        Previously computed distances to reuse; new pairs appended

    Returns
    -------
    pandas.DataFrame
        Distance matrix with columns including 'ID1', 'ID2', 'imputed_distance'
    """
    # The way the KDtree works, need to always redo that even if you have prior_df
    cr = gdf[[id_field,'geometry']].reset_index(drop=True)
    # should do an error if in epsg:4326
    # first getting the limited set if they are within geo-distance
    cent = cr.geometry.centroid
    cent_xy = np.vstack([cent.x,cent.y]).T
    tree = KDTree(cent_xy)
    idx, dis = tree.query_radius(cent_xy,r=limit,return_distance=True)
    res_pairs = []
    for i in range(cent_xy.shape[0]):
        n = cr.iloc[idx[i],0]
        tn = n.shape[0]
        il = [i]*tn
        f = cr.iloc[il,0]
        fx = cent_xy[il,0]
        fy = cent_xy[il,1]
        dx = cent_xy[idx[i],0]
        dy = cent_xy[idx[i],1]
        res_pairs.append(np.vstack([f,n,dis[i],fx,fy,dx,dy]).T)
    # the resulting numpy matrix
    res_pairs_np = np.concatenate(res_pairs)
    res_pairs_np = res_pairs_np[res_pairs_np[:,2] > 0,:]
    col = ['ID1','ID2','distance','X1','Y1','X2','Y2']
    res_pairs_df = pd.DataFrame(res_pairs_np,columns=col)
    # I should do a check to make sure that all locations are represented
    unloc = pd.unique(res_pairs_df['ID1'])
    tot_missing = (~cr[id_field].isin(unloc)).sum()
    if tot_missing > 0:
        print('Warning, the distance threshold is not large enough to connect')
        print('all locations, please choose a larger threshold')
    # filtering out the locations in the prior_df if available
    if prior_df is not None:
        print(f'Total size is {res_pairs_df.shape[0]}, filtering out prior {prior_df.shape[0]}')
        checkprior = res_pairs_df.shape[0] - prior_df.shape[0]
        res_pairs_mer = pd.merge(res_pairs_df,prior_df[['ID1','ID2','imputed_distance']],on=['ID1','ID2'],how='left')
        mis = res_pairs_mer['imputed_distance'].isna()
        res_pairs_df = res_pairs_mer[mis].reset_index(drop=True)
        if mis.sum() != checkprior:
            dif = mis.sum() - checkprior
            print(f'Note not all prior are merged in! Missing {dif} more than expected')
    result = calculate_network_distances(res_pairs_df,distance_type,gdf,buffer_distance)
    # combining back again
    if prior_df is not None:
        result = pd.concat([prior_df,result],ignore_index=True)
    # imputing distances using linear regression for those missing
    mis_data = result['network_distance'].isna()
    if mis_data.sum() > 0:
        print('Imputing missing data using linear regression')
        reg = linear_model.LinearRegression()
        rdnm = result[result['route_found']] # using all real data
        reg.fit(rdnm[['distance']],rdnm['network_distance'])
        pred = pd.Series(reg.predict(result[['distance']]),index=result.index)
        result['imputed_distance'] = result['network_distance'].fillna(pred)
    else:
        result['imputed_distance'] = result['network_distance']
    return result


def intersection_length(poly1,poly2,smb=1e-15):
    '''
    Length of the intersection between two shapely polygons
    
    poly1 - shapely polygon
    poly2 - shapely polygon
    smb - float, defaul 1e-15, small distance to buffer
    
    The way this works, I compute a very small buffer for
    whatever polygon is simpler (based on length)
    then take the intersection and divide by 2
    so not exact, but close enough for this work
    '''
    # buffer the less complicated edge of the two
    if poly1.length > poly2.length:
        p2, p1 = poly1, poly2
    else:
        p1, p2 = poly1, poly2
    # This basically returns a very skinny polygon
    pb = p1.buffer(smb,cap_style='flat').intersection(p2)
    return (pb.length-2*smb)/2

# pmed cannot calculate the distance matrix
# in the function, it takes too long and is to
# error prone
# have that outside
# result = get_distance(gdf,id_field,th,buffer_distance,distance_type)

class pmed():
    """
    gdf - geopandas dataframe with sub-areas
    call - string call field
    id_field - string field with unique IDs for areas
    ta - integer number of areas to create
    ine - float inequality constraint
    th - float distance threshold to make a decision variables
    dist_matrix - pandas dataframe with the distance matrix info
    """
    def __init__(self,gdf,calls_field,id_field,
                 ta,ine,th,dist_matrix):
        self.gdf = gdf
        self.Ta = ta
        self.In = ine
        self.Th = th
        self.id_field = id_field
        self.calls_field = calls_field
        self.mod_iter = 0
        # Creating the base dictionaries
        areas, cont_dict, call_dict = prep_dicts(gdf,id_field,calls_field)
        self.Ar = areas
        self.Co = cont_dict
        self.Ca = call_dict
        # Creating the network dictionary
        result = dist_matrix[['ID1','ID2','imputed_distance']].copy()
        # adding in self locations
        sa = pd.DataFrame([(a,a,0.0) for a in areas],columns=['ID1','ID2','imputed_distance'])
        result = pd.concat([result,sa],ignore_index=True)
        result['di'] = result[['ID2','imputed_distance']].apply(lambda x: {x.iloc[0]: x.iloc[1]},axis=1)
        def merge_di(x):
            merge_di = {}
            for i in x:
                merge_di.update(i)
            return merge_di
        res = result.groupby('ID1')['di'].agg(merge_di)
        res_di = res.to_dict()
        self.dist_matrix = result
        # Need to add in self locations as 0
        self.Di = res_di # this expects the full distance matrix
        # not running create problem, as you may need to modify some of these data elements
    def modify_cont(self,pairs):
        """
        Add additional contiguity connections between areas.

        pairs : list of tuples
            List of (area_id1, area_id2) pairs to add as neighbors
        """
        for a,b in pairs:
            self.Co[a].append(b)
            self.Co[b].append(a)

    def create_problem(self):
        """
        Build the PuLP optimization problem with all constraints.

        Creates decision variables, objective function, and constraints for:
        - Total number of districts
        - Workload inequality bounds
        - Contiguity requirements
        - Assignment coverage

        Sets self.model with the complete PuLP problem ready to solve.
        """
        # Assigning initial properties of object
        Ar = self.Ar
        Di = self.Di
        Co = self.Co
        Ca = self.Ca
        Ta = self.Ta
        In = self.In
        Th = self.Th
        DM = self.dist_matrix
        self.subtours = [] #empty subtours to start
        self.objective = -1 #objective values
        self.pairs = None #where to stuff the matched areas
        # Creating inequality metrics
        SumCalls = sum(Ca.values())
        MaxIneq = (SumCalls/Ta)*(1 + In)
        MinIneq = (SumCalls/Ta)*(1 - In)
        self.ineq = [MaxIneq,MinIneq]
        # Creating contiguity graph
        G = nx.Graph()
        for i in Ar:
            for j in Co[i]:
                G.add_edge(i,j)
        self.co_graph = G
        # Creating threshold vectors for decision variables
        near_locs = (DM['imputed_distance'] < Th)
        Thresh = DM[near_locs][['ID1','ID2']].values.tolist()
        NearAreas = DM[near_locs].groupby('ID1')['ID2'].agg(lambda x: x.tolist()).to_dict()
        RevNearAreas = DM[near_locs].groupby('ID2')['ID1'].agg(lambda x: x.tolist()).to_dict()
        self.NearAreas = NearAreas
        self.RevNearAreas = RevNearAreas
        self.Thresh = Thresh
        # Setting up the pulp problem
        P = pulp.LpProblem("P-Median",pulp.LpMinimize)
        # Decision variables
        assign_areas = _pulp_var_dicts(
                       P, "SD", [(s,d) for (s,d) in Thresh],
                       lowBound=0, upBound=1, cat=pulp.LpInteger)
        # Just setting the y_vars as the diagonal sources/destinations
        y_vars = {s:assign_areas[(s,s)] for s in Ar}
        tot_constraints = 0
        self.assign_areas = assign_areas
        self.y_vars = y_vars
        # Function to minimize
        P += pulp.lpSum(Ca[d]*Di[s][d]*assign_areas[(s,d)] for (s,d) in Thresh)
        # Constraint on max number of areas
        P += pulp.lpSum(y_vars[s] for s in Ar) == Ta
        tot_constraints += 1
        # Constraint no offbeat if local is not assigned (1)
        # Second is contiguity constraint
        for s,d in Thresh:
            P += assign_areas[(s,d)] - y_vars[s] <= 0
            tot_constraints += 1
            if s != d:
                # Identifying locations contiguous in nearest path
                both = set(nx.shortest_path(G,s,d)) & set(Co[d])
                # Or if nearer to the source
                nearer = [a for a in Co[d] if Di[s][a] < Di[s][d]]
                # Combining, should alwayss have at least 1
                comb = list( both | set(nearer) )
                # Contiguity constraint
                P += pulp.lpSum(assign_areas[(s,a)] for a in comb if a in NearAreas[s]) >= assign_areas[(s,d)]
                tot_constraints += 1
        # Constraint every destination covered once
        # Then Min/Max inequality constraints
        for (sl,dl) in zip(Ar,Ar):
            P += pulp.lpSum(assign_areas[(s,dl)] for s in RevNearAreas[dl]) == 1
            P += pulp.lpSum(assign_areas[(sl,d)]*Ca[d] for d in NearAreas[sl]) <= MaxIneq
            P += pulp.lpSum(assign_areas[(sl,d)]*Ca[d] for d in NearAreas[sl]) >= MinIneq*y_vars[sl]
            tot_constraints += 3
        self.model = P
        print(f'Total number of decision variables {len(Thresh)}')
        print(f'Total number of constraints {tot_constraints}')
        av_solv = pulp.listSolvers(onlyAvailable=True)
        print(f'Available solvers from pulp, {av_solv}')
    def write_lp(self,filename,**kwargs):
        """
        Write the model to an LP file format.

        filename : str
            Output file path
        **kwargs : dict
            Additional arguments passed to writeLP
        """
        self.model.writeLP(filename,**kwargs)
    def solve(self,solver=None):
        """
        For solver can either pass in None for default pulp, or various pulp solvers, e.g.
        solver = pulp.HiGHS(msg=False, timeLimit=1000)
        solver = pulp.CPLEX_CMD(msg=True, warmStart=True)
        solver = pulp.GLPK_CMD()
        CBC is pulp.COIN_CMD on PuLP 4 (pip install pulp[cbc]) and
        pulp.PULP_CBC_CMD on PuLP 3.
        run print( pulp.listSolvers(onlyAvailable=True) )
        to see available solvers on your machine
        """
        print(f'Starting to solve function at {datetime.now()}')
        self.mod_iter += 1
        stat, has_solution = _solve_problem(self.model, solver)
        print(f'Solve finished at {datetime.now()}')
        if stat != "Optimal":
            print(f"Status is {stat}")
            if has_solution:
                self.objective = pulp.value(self.model.objective)
                print(f'Objective value is {self.objective}, but beware not optimal')
            else:
                print('Unable to grab objective value')
        else:
            self.objective = pulp.value(self.model.objective)
            print(f"Status is optimal\ntotal weighted travel is {self.objective}")
        results = []
        if not has_solution:
            print('Unable to append results')
            return
        try:
            for (s,d) in self.Thresh:
                # Making approximate against potential floating point low values
                if self.assign_areas[(s,d)].varValue >= 0.98:
                    results.append((s,d,self.Di[s][d],self.Ca[d],self.Ca[d]*self.Di[s][d]))
            results_df = pd.DataFrame(results,columns=['Source','Dest','Dist','Calls','DWeightCalls'])
            self.pairs = results_df
            self.agg_stats = results_df.groupby('Source',as_index=False)['Calls'].sum()
            # Calculating number of unique areas as a check
            source_areas = pd.unique(results_df['Source'])
            tot_source = len(source_areas)
            if tot_source == self.Ta:
                print(f'Total source areas is {tot_source}, as you specified')
            else:
                print(f'Potential Error, total source areas is {tot_source}, specified {self.Ta} areas')
        except:
            print('Unable to append results')

    def solve_ortools(self, time_limit=10):
        """
        Solve the same districting model with OR-Tools CP-SAT.

        Call create_problem() first. Distances and workloads are scaled to
        integers (1 unit = 1/1000). On the four-cell example this matches
        the HiGHS objective. CP-SAT is worth timing on a small city grid
        before using it in place of HiGHS.
        """
        import time
        cp_model = optional_dependency(
            "ortools.sat.python.cp_model", "search",
            "OR-Tools patrol districting",
        )
        if not hasattr(self, "Thresh"):
            raise RuntimeError("call create_problem() before solve_ortools()")
        scale = 1000
        cp = cp_model.CpModel()
        assign = {
            (s, d): cp.new_bool_var(f"sd_{s}_{d}")
            for (s, d) in self.Thresh
        }
        cp.add(sum(assign[(s, s)] for s in self.Ar) == int(self.Ta))
        objective = []
        for s, d in self.Thresh:
            coef = int(round(float(self.Ca[d]) * float(self.Di[s][d]) * scale))
            objective.append(coef * assign[(s, d)])
            cp.add(assign[(s, d)] <= assign[(s, s)])
            if s != d:
                both = set(nx.shortest_path(self.co_graph, s, d)) & set(self.Co[d])
                nearer = [a for a in self.Co[d] if self.Di[s][a] < self.Di[s][d]]
                comb = [a for a in (both | set(nearer)) if a in self.NearAreas[s]]
                if comb:
                    cp.add(sum(assign[(s, a)] for a in comb) >= assign[(s, d)])
                else:
                    cp.add(assign[(s, d)] == 0)
        max_load = int(round(float(self.ineq[0]) * scale))
        min_load = int(round(float(self.ineq[1]) * scale))
        for area in self.Ar:
            covered = [assign[(s, area)] for s in self.RevNearAreas[area]]
            cp.add(sum(covered) == 1)
            load_terms = [
                int(round(float(self.Ca[d]) * scale)) * assign[(area, d)]
                for d in self.NearAreas[area]
            ]
            cp.add(sum(load_terms) <= max_load)
            cp.add(sum(load_terms) >= min_load * assign[(area, area)])
        cp.minimize(sum(objective))
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = float(time_limit)
        solver.parameters.num_search_workers = 1
        started = time.perf_counter()
        status = solver.solve(cp)
        self.ortools_seconds = time.perf_counter() - started
        self.ortools_status = solver.status_name(status)
        print(f"OR-Tools status {self.ortools_status} in {self.ortools_seconds:.3f}s")
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            print("Unable to append results")
            return
        self.objective = solver.objective_value / scale
        print(f"total weighted travel is {self.objective}")
        results = []
        for s, d in self.Thresh:
            if solver.value(assign[(s, d)]) == 1:
                results.append((s, d, self.Di[s][d], self.Ca[d], self.Ca[d] * self.Di[s][d]))
        self.pairs = pd.DataFrame(
            results, columns=["Source", "Dest", "Dist", "Calls", "DWeightCalls"],
        )
        self.agg_stats = self.pairs.groupby("Source", as_index=False)["Calls"].sum()

    def map_plot(self,savefile=None,show=False,ax=None):
        """
        Plot the districting solution on a map.

        savefile : str, optional
            File path to save the figure
        show : bool, default False
            Whether to display the plot
        ax : matplotlib.axes.Axes, optional
            Axes to plot on. If None, creates new figure.

        Returns
        -------
        matplotlib.axes.Axes or None
            Axes object if show=False and savefile=None
        """
        geo_map = self.gdf
        id_str = self.id_field
        # Merging in data into geoobject
        geo_mer = geo_map[[id_str,'geometry']].merge(self.pairs, left_on=id_str, right_on='Dest',indicator='check_merge')
        total_merge = (geo_mer['check_merge'] == 'both').sum()
        if total_merge != geo_map.shape[0]:
            print('Check the pairs/merge, not all are merged into basemap')
            print( geo_mer['check_merge'].value_counts() )
        # making centroid object for source and dissolve object
        source_locs = geo_mer[geo_mer['Source'] == geo_mer['Dest']].copy()
        diss_areas = geo_mer[['Source','geometry','Calls','DWeightCalls']].dissolve(by='Source',aggfunc='sum')
        # Now making the plot
        ax = geo_mer.plot(column='Source', cmap='Spectral', categorical=True,ax=ax)
        source_locs.geometry.centroid.plot(ax=ax,color='k',edgecolor='white')
        diss_areas.boundary.plot(ax=ax,facecolor=None,edgecolor='k')
        # no x/y ticks
        xticks = ax.get_xaxis().set_ticks([])
        yticks = ax.get_yaxis().set_ticks([])
        if savefile:
            plt.savefig(savefile, dpi=500, bbox_inches='tight')
        elif show is False:
            return ax
        else:
            plt.show()
    def collect_subtours(self):
        """
        Find and add constraints for non-contiguous district subtours.

        Identifies disconnected components in each district and adds
        subtour elimination constraints to the model.

        Returns
        -------
        int
            1 if no subtours found, 0 if subtours have zero calls (can be reassigned),
            -1 if subtours found and constraints added
        """
        subtours = []
        areas = pd.unique(self.pairs['Source']).tolist()
        for a in areas:
            a0 = self.pairs['Source'] == a
            a1_dest = self.pairs.loc[a0,'Dest'].tolist()
            subg = self.co_graph.subgraph(a1_dest).copy()
            # Connected components
            cc = [list(c) for c in nx.connected_components(subg)]
            # Any component that does not the source in it is a subtour
            if len(cc) == 1:
                print(f'Source {a} has no subtour')
            else:
                print(f'Source {a} has {len(cc)-1} subtours')
                for c in cc:
                    if a in c:
                        pass
                    else:
                        subtours.append((a,c))
        if len(subtours) >= 1:
            res_subtours = {}
            tot_sub = 0
            # Stats for how many calls/crimes are in those subtours
            for i,s in enumerate(subtours):
                tot_calls = 0
                for a in s[1]:
                    tot_calls += self.Ca[a]
                print(f'{i}: Subtour {s} has total {tot_calls} calls')
                tot_sub += tot_calls
            # Adding subtour constraints back into main problem
            for src,des in subtours:
                sub_check = len(des) - 1
                self.model += pulp.lpSum(self.assign_areas[(src,d)] for d in des) <= sub_check
            # if all locations have 0 calls, just reassigning them to contiguous areas
            # as they do not impact the objective function
            if tot_sub == 0:
                print('All subtours have 0 calls, can assign these locations to wherever convenient')
                self.last_subtour = subtours
                return 0
            # Adding subtours into model object
            self.last_subtour = subtours
            self.subtours += subtours
            # Message to warm start
            print('When resolving model, may wish to use warmStart=True if available for solver')
            return -1
        else:
            print('No subtours found, your solution appears OK')
            return 1
    def clean_zero(self):
        """
        Reassign disconnected areas with zero calls to neighboring districts.

        For subtours containing only zero-call areas, assigns them to adjacent
        districts based on shared border length. Updates self.pairs in place.
        """
        ls = []
        for s,d in self.last_subtour:
            ls += d
        while ls:
            # step2, calculate shared border
            max_bord = 0
            for l in ls:
                # remove the other disjointed nodes
                G2 = self.co_graph.copy()
                G2.remove_nodes_from(set(ls) - set([l]))
                # get neighbors that are attached
                ne = G2.neighbors(l)
                l1 = self.gdf.loc[self.gdf[self.id_field] == l,'geometry'].iloc[0]
                # get the shared border length
                # could also select based on nearest to source
                for n in ne:
                    # if max, select that one
                    l2 = self.gdf.loc[self.gdf[self.id_field] == n,'geometry'].iloc[0]
                    resl = intersection_length(l1,l2)
                    if resl > max_bord:
                        max_bord = resl
                        fin_l = l
                        share_l = n
            # just a double check to exit if there is a problem
            if max_bord == 0:
                print(f'Remaining areas to merge are {ls}')
                print('There is some issue with no further shared border locations available')
            # step3, for edge longest shared border not in subtour, merge
            new_source = self.pairs.loc[self.pairs['Dest'] == share_l,'Source'].iloc[0]
            self.pairs.loc[self.pairs['Dest'] == fin_l,'Source'] = new_source
            print(f'Reassigning location {fin_l} to new source {new_source}')
            # might also change the problem vars
            # remove from ls
            ls.remove(fin_l)


class SiteSelection:
    def __init__(self, crime_locations, site_locations, num_sites, limit_dist=1e9,
                 problem='minsum'):
        """
        Initialize the site selection p-median problem solver.
        
        Parameters:
        crime_locations: dataframe [(x, y, count), ...] where x,y are coordinates and count is crime count
        site_locations: dataframe [(x, y), ...] where x,y are potential site coordinates
        num_sites: int, number of sites to select
        limit_dist: float, limit the distance matrix to within a specified value
        problem: string, either 'minsum' (default), or 'minmax'. Minsum minimizes the sum of
                 all the distances, minmax minimizes the maximum travel
        """
        self.num_sites = num_sites
        self.limit_dist = limit_dist
        self.problem = problem
        
        # Create crime dataframe
        self.crime_df = crime_locations[['x','y','count']].copy()
        self.crime_df.columns = ['cx', 'cy', 'count']
        self.crime_df['cid'] = range(len(self.crime_df))
        
        # Create site dataframe
        self.site_df = site_locations[['x','y']].copy()
        self.site_df.columns = ['dx', 'dy']
        self.site_df['did'] = range(len(self.site_df))
        
        # Create distance matrix
        self._create_distance_matrix()
        
        # Initialize problem variables
        self.prob = None
        self.x = None  # site location variables
        self.y = None  # assignment variables
        self.z = None  # if minmax, max distance
        self.solved = False
        self.solution = None
        
    def _create_distance_matrix(self):
        """Create the distance matrix between all sites and crime locations."""
        self.dist = get_euclid_distance(self.site_df,self.crime_df,self.limit_dist,
                                        d1xy=['dx','dy'],d2xy=['cx','cy'])
        self.dist.columns = ['did','cid','dist']
        self.dist[['did','cid']] = self.dist[['did','cid']].astype(int)
        self.dist['count'] = self.crime_df.iloc[self.dist['cid'],2].values
        self.dist.set_index(['did', 'cid'], inplace=True)
    
    def _create_problem(self):
        """Create the PuLP optimization problem."""
        # Create the problem
        self.prob = pulp.LpProblem("P-median", pulp.LpMinimize)
        
        # Decision variables
        # x[i] = 1 if site is placed at location i, 0 otherwise
        self.x = _pulp_var_dicts(self.prob, "site_location",
                                self.site_df['did'].tolist(),
                                cat="Binary")
        
        # y[i,j] = 1 if crime location j is assigned to site at location i, 0 otherwise
        self.y = _pulp_var_dicts(self.prob, "assignment",
                                [(i, j) for i,j in self.dist.index],
                                cat="Binary")
        
        # If minmax, additional z-variable for the max
        if self.problem == 'minmax':
            max_distance = self.dist['dist'].max()
            self.z = _pulp_var(self.prob, "maxdist", lowBound=0, upBound=max_distance)
            # Objective, minimize max distance -- count does not matter!
            self.prob += pulp.lpSum(self.z)
            # Constraint, z is always greater than y*dist
            for i,j in self.dist.index:
                self.prob += pulp.lpSum(self.y[(i,j)]*self.dist.loc[(i,j),'dist']) <= self.z
        else:
            # Objective function: minimize total weighted distance
            self.prob += pulp.lpSum([self.crime_df.loc[j, 'count'] * self.dist.loc[(i,j), 'dist'] * self.y[(i,j)] 
                               for i,j in self.dist.index])
        
        # Constraint 1: Select exactly num_sites site locations
        self.prob += pulp.lpSum([self.x[i] for i in self.site_df['did']]) == self.num_sites
        
        # Constraint 2: Each crime location must be assigned to exactly one site
        for j in self.crime_df['cid']:
            self.prob += pulp.lpSum([self.y[(i,j)] for i in self.site_df['did'] if (i,j) in self.y]) == 1
        
        # Constraint 3: Can only assign to selected site locations
        for i,j in self.dist.index:
            self.prob += self.y[(i,j)] <= self.x[i]
    
    def solve(self,solver=None):
        """
        Solve the p-median problem and return the solution.
        For solver can either pass in None for default pulp, or various pulp solvers, e.g.
        solver = pulp.HiGHS(msg=False, timeLimit=1000)
        solver = pulp.CPLEX_CMD(msg=True, warmStart=True)
        solver = pulp.GLPK_CMD()
        CBC is pulp.COIN_CMD on PuLP 4 (pip install pulp[cbc]) and
        pulp.PULP_CBC_CMD on PuLP 3.
        run print( pulp.listSolvers(onlyAvailable=True) )
        to see available solvers on your machine
        
        Returns:
        dict: Solution dictionary containing status, objective value, selected sites, and assignments
        """
        if self.prob is None:
            self._create_problem()
        
        print(f'Starting to solve function at {datetime.now()}')
        stat, has_solution = _solve_problem(self.prob, solver)
        self.solved = True
        print(f'Solve finished at {datetime.now()}')
        # Extract solution
        solution = {
            'status': stat,
            'optimal_value': pulp.value(self.prob.objective) if has_solution else None,
            'selected_locations': [],
            'assignments': []
        }
        if not has_solution:
            solution['assignments'] = pd.DataFrame(solution['assignments'])
            self.solution = solution
            return
        
        # Get selected site locations
        for i in self.site_df['did']:
            if self.x[i].varValue == 1:
                solution['selected_locations'].append({
                    'site_id': i,
                    'position': (self.site_df.loc[i, 'dx'], self.site_df.loc[i, 'dy'])
                })
        
        # Get crime assignments
        for i,j in self.dist.index:
            if self.y[(i,j)].varValue == 1:
                solution['assignments'].append({
                         'crime_id': j,
                        'site_id': i,
                        'crime_position': (self.crime_df.loc[j, 'cx'], self.crime_df.loc[j, 'cy']),
                        'site_position': (self.site_df.loc[i, 'dx'], self.site_df.loc[i, 'dy']),
                        'distance': self.dist.loc[(i,j), 'dist'],
                        'crime_count': self.crime_df.loc[j, 'count']
                    })
        solution['assignments'] = pd.DataFrame(solution['assignments'])
        
        self.solution = solution
    
    def plot_solution(self, ax=None, figsize=(12, 8),colors=None,size_range=(20,300),lines=True):
        """
        Create a visualization of the solution.
        
        Parameters:
        ax: matplotlib axes object (optional, if None will create new figure)
        figsize: tuple, figure size (default (12, 8)) - only used if ax is None
        colors: list, custom colors for site-crime pairs (optional)
        size_mod: float, plots crimes as varying circle sizes, default 20
        """
        if not self.solved:
            raise ValueError("Problem must be solved before plotting. Call solve() first.")
        
        # Create figure and axes if not provided
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        
        # Get selected sites
        rays = self.solution['assignments'].copy()
        site_df = rays[['site_id','site_position']].drop_duplicates()
        selected_sites = site_df['site_id'].tolist()
        
        # Define colors for each selected pair
        if colors is None:
            # Use a colormap to generate distinct colors
            color_map = plt.cm.Set1  # or plt.cm.tab10 for more colors
            color_vals = [color_map(i) for i in range(len(selected_sites))]
        else:
            color_vals = [to_rgb(c) for c in colors]
        
        color_di = dict(zip(selected_sites,color_vals))
        rays['colors'] = rays['site_id'].map(color_di)
        rays[['x','y']] = pd.DataFrame(rays['crime_position'].to_list(),index=rays.index)
        site_df['colors'] = site_df['site_id'].map(color_di)
        site_df[['x','y']] = pd.DataFrame(site_df['site_position'].to_list(),index=site_df.index)
        
        # Plot lines first
        if lines:
            seg = rays[['crime_position','site_position']].values.tolist()
            lc = LineCollection(seg,colors=rays['colors'])
            ax.add_collection(lc)
        
        # Then plot crimes
        cmin, cmax = rays['crime_count'].min(), rays['crime_count'].max()
        cscale = (rays['crime_count'] - cmin)/(cmax-cmin)
        vmin, vmax = size_range
        vscale = cscale*(vmax - vmin) + vmin
        ax.scatter(rays['x'],rays['y'],s=vscale,
                   c=rays['colors'],edgecolors='k',alpha=0.7)
        
        # Then plot the selected site locations
        ax.scatter(site_df['x'],site_df['y'], 
                   s=0.75*(vmax-vmin) + vmin, c=site_df['colors'],marker='s', edgecolors='k', linewidth=2)
        
        # Create legend, just use grey (does not use for now)
        #legend_elements = []
        #legend_elements.append(
        #        Line2D([0], [0], marker='s', color='w', markerfacecolor='grey',
        #               markersize=10, markeredgecolor='black', markeredgewidth=1,
        #               label=f'Selected Site')
        #    )
        #legend_elements.append(
        #        Line2D([0], [0], marker='o', color='w', markerfacecolor='grey',
        #               markersize=8, markeredgecolor='black', markeredgewidth=1,
        #               alpha=0.7, label=f'Crimes')
        #    )
        
        # Only call tight_layout and show if we created the figure
        if ax.figure == plt.gcf():
            plt.tight_layout()
            #ax.legend(handles=legend_elements, bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.show()
        
        return ax




# ---------------------------------------------------------------------------
# Fair camera siting
#
# Maximal covering: K cameras, each crime counted once, with an optional cap
# on the minority share of residents living near the chosen cameras.
# Adapted from https://github.com/apwheele/FairCameraSiting
# ---------------------------------------------------------------------------

"""Maximal covering integer program for camera siting, with a fairness constraint."""

import heapq
import time
from dataclasses import dataclass

import numpy as np
from scipy import sparse


@dataclass
class CoverProblem:
    """Inputs for the maximal covering model.

    cover : sparse (n_demand x n_candidate) 0/1 matrix, 1 when a candidate
        site is within the camera radius of a demand location.
    crimes : crime count at each demand location.
    pop_total, pop_minority : residents within the camera radius of each
        candidate site (from the dasymetric allocation).
    """

    cover: sparse.csr_matrix
    crimes: np.ndarray
    pop_total: np.ndarray
    pop_minority: np.ndarray

    def fair_coef(self, max_minority: float) -> np.ndarray:
        return self.pop_minority - max_minority * self.pop_total

    def captured(self, selected: np.ndarray) -> float:
        hit = np.asarray(self.cover[:, selected].sum(axis=1)).ravel() > 0
        return float(self.crimes[hit].sum())

    def minority_share(self, selected: np.ndarray) -> float:
        tot = self.pop_total[selected].sum()
        return float(self.pop_minority[selected].sum() / tot) if tot > 0 else float("nan")


@dataclass
class CoverSolution:
    k: int
    max_minority: float | None
    selected: np.ndarray
    captured: float
    greedy_captured: float | None
    upper_bound: float | None
    status: str
    mip_gap: float | None
    seconds: float


def greedy_cover(
    prob: CoverProblem, k: int, penalty: np.ndarray | None = None, initial: np.ndarray | None = None
) -> np.ndarray:
    """Lazy greedy maximal covering: repeatedly add the site with the largest
    marginal gain in uncovered crimes, minus an optional fixed per-site
    ``penalty``, starting from the ``initial`` sites if given. Marginal gains
    only shrink as sites are added, so stale heap entries are upper bounds and
    lazy evaluation returns the exact greedy sequence.
    """
    cover = prob.cover.tocsc()
    crimes = prob.crimes.astype(float)
    pen = np.zeros(cover.shape[1]) if penalty is None else penalty
    covered = np.zeros(cover.shape[0], dtype=bool)
    selected = [] if initial is None else [int(j) for j in initial]
    if selected:
        covered[cover[:, selected].indices] = True
    gain = np.asarray(cover.T @ (crimes * ~covered)).ravel()
    taken = np.zeros(cover.shape[1], dtype=bool)
    taken[selected] = True
    heap = [(-(g - p), j) for j, (g, p) in enumerate(zip(gain, pen)) if not taken[j]]
    heapq.heapify(heap)
    while len(selected) < k and heap:
        neg, j = heapq.heappop(heap)
        rows = cover.indices[cover.indptr[j] : cover.indptr[j + 1]]
        score = crimes[rows][~covered[rows]].sum() - pen[j]
        if -neg > score + 1e-9:
            heapq.heappush(heap, (-score, j))
            continue
        selected.append(j)
        covered[rows] = True
    return np.array(selected, dtype=int)


def greedy_fair(
    prob: CoverProblem, k: int, max_minority: float, iters: int = 14, initial: np.ndarray | None = None
) -> np.ndarray | None:
    """Greedy start satisfying the minority-share cap, or None if none found.

    Penalizes each site by ``lam * (m_j - p t_j)`` and bisects on ``lam`` for
    the smallest penalty whose greedy solution satisfies the cap.
    """
    coef = prob.fair_coef(max_minority)
    feasible = lambda sel: coef[sel].sum() <= 0
    sel = greedy_cover(prob, k, initial=initial)
    if feasible(sel):
        return sel
    lo, hi, best = 0.0, 1e-3, None
    while hi < 1e3:
        sel = greedy_cover(prob, k, hi * coef, initial=initial)
        if feasible(sel):
            best = sel
            break
        lo, hi = hi, hi * 4
    if best is None:
        return None
    for _ in range(iters):
        mid = (lo + hi) / 2
        sel = greedy_cover(prob, k, mid * coef, initial=initial)
        if feasible(sel):
            hi, best = mid, sel
        else:
            lo = mid
    return best


def lp_relaxation(prob: CoverProblem, k: int, max_minority: float | None = None) -> tuple[float, np.ndarray]:
    """Solve the LP relaxation (0 <= x_j <= 1) of the full covering model.

    Requires the optional highspy package (``pip install "crimepy-cdc[opt]"``).

    Built directly in highspy (vectorized) and solved by interior point, which
    is much faster than row-by-row construction for the full problem. Returns
    the relaxation's objective, an upper bound on crimes any ``k`` sites can
    capture, and the fractional site values.
    """
    import highspy
    cover = prob.cover.tocsr()
    n_dem, n_cand = cover.shape
    n = n_cand + n_dem
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("solver", "ipm")
    inf = highspy.kHighsInf
    h.addVars(n, np.zeros(n), np.ones(n))
    h.changeColsCost(n, np.arange(n, dtype=np.int32), np.concatenate([np.zeros(n_cand), -prob.crimes]))
    rows = sparse.hstack([-cover, sparse.eye(n_dem)]).tocsr()
    h.addRows(
        n_dem, np.full(n_dem, -inf), np.zeros(n_dem), rows.nnz,
        rows.indptr[:-1].astype(np.int32), rows.indices.astype(np.int32), rows.data.astype(float),
    )
    h.addRow(k, k, n_cand, np.arange(n_cand, dtype=np.int32), np.ones(n_cand))
    if max_minority is not None:
        h.addRow(-inf, 0.0, n_cand, np.arange(n_cand, dtype=np.int32), prob.fair_coef(max_minority))
    h.run()
    if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        return float("nan"), np.zeros(n_cand)
    x = np.array(h.getSolution().col_value)[:n_cand]
    return -h.getInfo().objective_function_value, x


def restrict(prob: CoverProblem, sites: np.ndarray) -> CoverProblem:
    """Covering problem limited to candidate ``sites``.

    Demand locations no site can reach are dropped, and locations reached by
    exactly the same set of sites are merged (summing crimes), which leaves the
    optimum over ``sites`` unchanged.
    """
    sub = prob.cover[:, sites].tocsr()
    reach = np.flatnonzero(sub.getnnz(axis=1) > 0)
    sub = sub[reach]
    sub.sort_indices()
    groups: dict[bytes, int] = {}
    gid = np.empty(len(reach), dtype=int)
    for r in range(len(reach)):
        gid[r] = groups.setdefault(sub.indices[sub.indptr[r] : sub.indptr[r + 1]].tobytes(), len(groups))
    first = np.unique(gid, return_index=True)[1]
    return CoverProblem(
        cover=sub[first],
        crimes=np.bincount(gid, weights=prob.crimes[reach]),
        pop_total=prob.pop_total[sites],
        pop_minority=prob.pop_minority[sites],
    )


def solve_siting(
    prob: CoverProblem,
    k: int,
    max_minority: float | None = None,
    gap: float = 0.0025,
    time_limit: float = 150,
    base: np.ndarray | None = None,
) -> dict:
    """Full solution strategy used in the paper.

    1. LP relaxation of the full model: an upper bound, and the sites with
       positive fractional value.
    2. Starting solution: the better of a fresh greedy solution and, when
       ``base`` (a solution for fewer cameras under the same cap) is given,
       ``base`` extended greedily to ``k`` sites. Under a minority cap both use
       the penalized greedy.
    3. The integer program over the LP support plus the starting sites, warm
       started and solved with pulp + HiGHS. The start is kept if the
       time-limited solve does not improve on it.
    """
    t0 = time.time()
    lp_bound, xfrac = lp_relaxation(prob, k, max_minority)

    def fill(initial):
        if max_minority is None:
            return greedy_cover(prob, k, initial=initial)
        return greedy_fair(prob, k, max_minority, initial=initial)

    greedy = fill(None)
    starts = [s for s in [greedy, fill(base) if base is not None else None] if s is not None]
    start = max(starts, key=prob.captured) if starts else None
    sites = np.flatnonzero(xfrac > 1e-6)
    for s in starts:
        sites = np.union1d(sites, s)
    out = {
        "k": k,
        "max_minority": max_minority,
        "lp_bound": lp_bound,
        "greedy_captured": prob.captured(greedy) if greedy is not None else np.nan,
        "start_captured": prob.captured(start) if start is not None else np.nan,
        "n_sites_restricted": len(sites),
    }
    if len(sites) < k:
        out.update(status="Infeasible", captured=np.nan, selected=np.array([], dtype=int), seconds=time.time() - t0)
        return out
    sub = restrict(prob, sites)
    sub_start = np.searchsorted(sites, start) if start is not None else None
    sol = solve_cover(sub, k, max_minority, gap=gap, time_limit=time_limit, start_sites=sub_start)
    selected = sites[sol.selected] if len(sol.selected) else np.array([], dtype=int)
    captured = prob.captured(selected) if len(selected) else np.nan
    # Keep the starting solution if the time-limited MIP did not improve on it.
    if start is not None and (np.isnan(captured) or out["start_captured"] > captured):
        selected, captured = start, out["start_captured"]
    out.update(
        status=sol.status,
        restricted_bound=sol.upper_bound,
        restricted_gap=sol.mip_gap,
        captured=captured,
        minority_share=prob.minority_share(selected) if len(selected) else np.nan,
        selected=np.sort(selected),
        seconds=time.time() - t0,
    )
    return out


def _highs_solver(start=None, **kwargs):
    """pulp's HiGHS interface, plus an optional MIP start. Built on first use
    so importing crimepy.pmed does not require PuLP or HiGHS."""
    import highspy

    class HiGHSWarm(pulp.HiGHS):
        def __init__(self, start=None, **kwargs):
            super().__init__(**kwargs)
            self.start = start

        def buildSolverModel(self, lp):
            super().buildSolverModel(lp)
            if not self.start:
                return
            # PuLP 3 numbers columns with var.index inside buildSolverModel.
            # PuLP 4 uses var.id and does not set var.index. Column j is that id.
            variables = list(lp.variables())
            columns = []
            for i, var in enumerate(variables):
                col = getattr(var, "id", None)
                if col is None:
                    col = getattr(var, "index", None)
                columns.append(i if col is None else int(col))
            width = max(columns) + 1 if columns else 0
            values = [0.0] * width
            for col, var in zip(columns, variables):
                values[col] = float(self.start.get(var.name, 0.0))
            sol = highspy.HighsSolution()
            sol.col_value = values
            sol.value_valid = True
            lp.solverModel.setSolution(sol)

    return HiGHSWarm(start=start, **kwargs)


def _mip_upper_bound(solver_model, info):
    """Best MIP bound in the camera problem's maximization sense.

    PuLP 3 asks HiGHS to minimize the negated objective, so the bound comes
    back with the opposite sign. PuLP 4 keeps the maximize sense.
    ``getObjectiveSense`` returns ``(status, sense)`` on current HiGHS builds.
    """
    import highspy

    raw = float(info.mip_dual_bound)
    if not np.isfinite(raw):
        return None
    sense = solver_model.getObjectiveSense()
    if isinstance(sense, tuple):
        sense = sense[-1]
    if sense == highspy.ObjSense.kMaximize:
        return raw
    return -raw


def solve_cover(
    prob: CoverProblem,
    k: int,
    max_minority: float | None = None,
    gap: float = 0.005,
    time_limit: float = 600,
    threads: int | None = None,
    warm_start: bool = True,
    msg: bool = False,
    start_sites: np.ndarray | None = None,
) -> CoverSolution:
    """Choose ``k`` sites maximizing covered crimes, each crime counted once.

    maximize   sum_i c_i y_i
    subject to y_i <= sum_{j in N(i)} x_j      for every demand location i
               sum_j x_j = k
               sum_j x_j (m_j - p t_j) <= 0    (only when ``max_minority`` = p)
               x_j in {0, 1},  0 <= y_i <= 1

    Because y_i is maximized and bounded by 1, a location covered by several
    cameras still contributes its crimes only once. The fairness constraint
    caps the minority share of resident-camera exposures (residents within the
    radius of each selected camera, summed over cameras) at ``p``.

    The MIP is warm started from ``start_sites`` when given, otherwise from a
    greedy solution (when ``warm_start``).
    """
    t0 = time.time()
    cover = prob.cover.tocsr()
    n_dem, n_cand = cover.shape

    start, greedy_captured = None, None
    if warm_start or start_sites is not None:
        if start_sites is not None:
            sel0 = start_sites
        else:
            sel0 = greedy_cover(prob, k) if max_minority is None else greedy_fair(prob, k, max_minority)
        if sel0 is not None:
            greedy_captured = prob.captured(sel0)
            hit = np.asarray(cover[:, sel0].sum(axis=1)).ravel() > 0
            start = {f"x{j:05d}": 1.0 for j in sel0}
            start.update({f"y{i:05d}": 1.0 for i in np.flatnonzero(hit)})

    model = pulp.LpProblem("camera_cover", pulp.LpMaximize)
    x = [_pulp_var(model, f"x{j:05d}", cat=pulp.LpBinary) for j in range(n_cand)]
    y = [_pulp_var(model, f"y{i:05d}", lowBound=0, upBound=1) for i in range(n_dem)]
    weights = prob.crimes.astype(float)
    model += pulp.lpSum(weights[i] * y[i] for i in range(n_dem))
    for i in range(n_dem):
        cols = cover.indices[cover.indptr[i] : cover.indptr[i + 1]]
        model += y[i] <= pulp.lpSum(x[j] for j in cols), f"cov{i}"
    model += pulp.lpSum(x) == k, "k"
    if max_minority is not None:
        coef = prob.fair_coef(max_minority)
        model += pulp.lpSum(
            float(coef[j]) * x[j] for j in range(n_cand) if coef[j] != 0
        ) <= 0, "fair"

    solver = _highs_solver(start=start, msg=msg, gapRel=gap, timeLimit=time_limit, threads=threads)
    model.solve(solver)
    h = model.solverModel
    status = h.modelStatusToString(h.getModelStatus())
    info = h.getInfo()
    has_sol = h.getInfo().primal_solution_status > 0
    if has_sol:
        selected = np.flatnonzero(np.array([(v.varValue or 0) > 0.5 for v in x]))
        captured = prob.captured(selected)
    else:
        selected, captured = np.array([], dtype=int), float("nan")
    bound = _mip_upper_bound(h, info)
    return CoverSolution(
        k=k,
        max_minority=max_minority,
        selected=selected,
        captured=captured,
        greedy_captured=greedy_captured,
        upper_bound=bound,
        status=status,
        mip_gap=float(info.mip_gap),
        seconds=time.time() - t0,
    )



# ---------------------------------------------------------------------------
# Coordinated probability-weighted drone search
#
# Fixed-budget paths on a grid that together cover as much probability as
# possible, without sharing a cell. Adapted from
# https://github.com/apwheele/optimal-search-drone-routing
# ---------------------------------------------------------------------------

"""Probability-weighted, coordinated search paths on a regular grid.

The scalable solver uses a route-generation/set-packing decomposition:

1. Generate many valid elementary paths using compact sweep templates and
   adaptive endpoint beam search.
2. Use CP-SAT to choose exactly k mutually disjoint paths with maximum reward.
3. Add nearby translations of the selected paths and re-solve, closing packing
   gaps caused by pruning routes that were weaker in isolation.

An independent time-indexed CP-SAT model is included for small-instance
optimality checks.
"""

from dataclasses import dataclass
from math import ceil, sqrt
from time import perf_counter
from typing import Iterable, Sequence

import numpy as np
from matplotlib import patheffects

from ._optional import optional_dependency

# CP-SAT set packing. Loaded the first time a plan is solved.
_cp_model = optional_dependency(
    "ortools.sat.python.cp_model", "search", "Coordinated drone search paths",
)


@dataclass(frozen=True)
class Candidate:
    """One feasible search route and its collected probability."""

    path: tuple[int, ...]
    score: float
    source: str


@dataclass
class PlanResult:
    """Selected routes and optimization diagnostics."""

    paths: list[list[int]]
    score: float
    status: str
    runtime_seconds: float
    candidate_bound: float
    candidate_gap: float
    global_relaxation_bound: float
    candidate_count: int


def make_probability_surface(
    grid_size: int = 100, extent: float = 10.0, bandwidth: float = 2.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reproduce the three-mode Gaussian KDE surface from Wheeler's scripts.

    The omitted Gaussian normalizing constant cancels when cell weights are
    normalized to sum to one.
    """

    centers = np.array(
        [(1, 5), (6.5, 1), (8, 2), (9.5, 3), (8, 8), (8, 9), (9, 8), (9, 9)],
        dtype=float,
    )
    repeats = np.array([13, 5, 5, 5, 4, 4, 4, 4])
    axis = np.linspace(0.0, extent, grid_size)
    x, y = np.meshgrid(axis, axis)
    density = np.zeros_like(x, dtype=float)
    # Accumulate weighted centers rather than materializing N x 44 x 2
    # differences. This is equivalent to repeating the centers and scales to
    # million-cell rasters without a multi-gigabyte temporary array.
    for (center_x, center_y), weight in zip(centers, repeats):
        squared_distance = (x - center_x) ** 2 + (y - center_y) ** 2
        density += weight * np.exp(-squared_distance / (2.0 * bandwidth**2))
    probability = density / density.sum()
    return x, y, probability


def _neighbor_ids(node: int, shape: tuple[int, int]) -> list[int]:
    rows, cols = shape
    row, col = divmod(int(node), cols)
    result: list[int] = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr, nc = row + dr, col + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                result.append(nr * cols + nc)
    return result


def path_score(probability: np.ndarray, paths: Sequence[Sequence[int]]) -> float:
    """Return total probability covered by a collection of paths."""

    flat = probability.ravel()
    return float(sum(flat[node] for path in paths for node in path))


def update_probability_after_no_detection(
    probability: np.ndarray,
    searched_paths: Sequence[Sequence[int]],
    detection_probability: float | np.ndarray = 1.0,
) -> np.ndarray:
    """Bayesian-update a target surface after an unsuccessful search round.

    ``detection_probability`` is the probability of detecting the target when
    its cell is searched.  It may be a scalar or an array matching the surface.
    Perfect detection sets searched cells to zero; imperfect detection reduces
    but does not eliminate them.  The returned posterior always sums to one.
    """

    prior = np.asarray(probability, dtype=float)
    if prior.ndim != 2 or np.any(prior < 0) or not np.isfinite(prior).all():
        raise ValueError("probability must be a finite, nonnegative 2-D array")
    if prior.sum() <= 0:
        raise ValueError("probability must contain positive mass")
    detection = np.asarray(detection_probability, dtype=float)
    try:
        detection = np.broadcast_to(detection, prior.shape)
    except ValueError as error:
        raise ValueError("detection_probability must be scalar or match the surface") from error
    if np.any((detection < 0) | (detection > 1)) or not np.isfinite(detection).all():
        raise ValueError("detection_probability values must lie between zero and one")

    searched = np.zeros(prior.size, dtype=bool)
    for path in searched_paths:
        nodes = np.asarray(path, dtype=int)
        if np.any((nodes < 0) | (nodes >= prior.size)):
            raise ValueError("searched_paths contains an out-of-grid cell")
        searched[nodes] = True
    likelihood_no_detection = np.ones(prior.size, dtype=float)
    likelihood_no_detection[searched] = 1.0 - detection.ravel()[searched]
    posterior = prior.ravel() * likelihood_no_detection
    normalizer = float(posterior.sum())
    if normalizer <= 0:
        raise ValueError("the negative observation eliminates all prior probability mass")
    return (posterior / normalizer).reshape(prior.shape)


def validate_paths(
    paths: Sequence[Sequence[int]], shape: tuple[int, int], expected_length: int | None = None
) -> None:
    """Raise ValueError unless routes are simple, disjoint, and 8-connected."""

    rows, cols = shape
    all_nodes: list[int] = []
    for drone, path in enumerate(paths):
        if expected_length is not None and len(path) != expected_length:
            raise ValueError(f"drone {drone} has {len(path)} cells, expected {expected_length}")
        if len(set(path)) != len(path):
            raise ValueError(f"drone {drone} revisits a cell")
        for node in path:
            if not 0 <= int(node) < rows * cols:
                raise ValueError(f"drone {drone} contains an out-of-grid cell")
        for left, right in zip(path, path[1:]):
            lr, lc = divmod(int(left), cols)
            rr, rc = divmod(int(right), cols)
            if max(abs(lr - rr), abs(lc - rc)) != 1:
                raise ValueError(f"drone {drone} has a nonadjacent move: {left} -> {right}")
        all_nodes.extend(int(node) for node in path)
    if len(set(all_nodes)) != len(all_nodes):
        raise ValueError("two drones receive credit for the same cell")


def isolated_uncovered_cells(
    paths: Sequence[Sequence[int]], shape: tuple[int, int]
) -> list[int]:
    """Return unsearched interior cells enclosed by four searched neighbors.

    The definition uses orthogonal neighbors: a cell is an isolated one-cell
    hole when its north, south, east, and west neighbors are all searched.
    Boundary cells cannot be enclosed and are therefore never returned.
    """

    rows, cols = shape
    covered = {int(node) for path in paths for node in path}
    possible: set[int] = set()
    for node in covered:
        row, col = divmod(node, cols)
        if row > 0:
            possible.add(node - cols)
        if row + 1 < rows:
            possible.add(node + cols)
        if col > 0:
            possible.add(node - 1)
        if col + 1 < cols:
            possible.add(node + 1)
    holes: list[int] = []
    for node in possible - covered:
        row, col = divmod(node, cols)
        if 0 < row < rows - 1 and 0 < col < cols - 1:
            neighbors = (node - cols, node + cols, node - 1, node + 1)
            if all(neighbor in covered for neighbor in neighbors):
                holes.append(node)
    return sorted(holes)


def _canonical(path: Sequence[int]) -> tuple[int, ...]:
    route = tuple(int(node) for node in path)
    reverse = route[::-1]
    return min(route, reverse)


def _snake_template(length: int, width: int) -> np.ndarray:
    height = ceil(length / width)
    coordinates: list[tuple[int, int]] = []
    for row in range(height):
        columns: Iterable[int] = range(width) if row % 2 == 0 else range(width - 1, -1, -1)
        coordinates.extend((row, col) for col in columns)
    return np.asarray(coordinates[:length], dtype=np.int16)


def _template_transforms(coordinates: np.ndarray) -> list[np.ndarray]:
    """Return unique rotations/reflections of a relative-coordinate path."""

    variants: dict[tuple[tuple[int, int], ...], np.ndarray] = {}
    for swap in (False, True):
        for sign_row in (-1, 1):
            for sign_col in (-1, 1):
                transformed = coordinates[:, [1, 0]] if swap else coordinates.copy()
                transformed = transformed * np.array([sign_row, sign_col], dtype=np.int16)
                transformed = transformed - transformed.min(axis=0)
                key = tuple(map(tuple, transformed.tolist()))
                reverse_key = key[::-1]
                canonical_key = min(key, reverse_key)
                variants[canonical_key] = transformed
    return list(variants.values())


def _useful_widths(length: int) -> list[int]:
    limit = min(length, max(10, int(2.2 * sqrt(length))))
    if limit <= 18:
        return list(range(1, limit + 1))
    widths = set(range(1, 11))
    widths.update(np.linspace(12, limit, 10, dtype=int).tolist())
    widths.update({max(1, int(sqrt(length))), max(1, int(round(sqrt(length) / 2)))})
    return sorted(width for width in widths if width <= length)


def _promising_anchors(
    scores: np.ndarray, global_count: int = 20, spatial_bins: int = 4
) -> set[tuple[int, int]]:
    """Keep globally strong anchors plus the best anchor in each spatial bin."""

    flat = scores.ravel()
    count = min(global_count, flat.size)
    indices = np.argpartition(flat, -count)[-count:] if count < flat.size else np.arange(flat.size)
    anchors = {tuple(map(int, np.unravel_index(index, scores.shape))) for index in indices}
    row_edges = np.linspace(0, scores.shape[0], spatial_bins + 1, dtype=int)
    col_edges = np.linspace(0, scores.shape[1], spatial_bins + 1, dtype=int)
    for row_bin in range(spatial_bins):
        for col_bin in range(spatial_bins):
            r0, r1 = row_edges[row_bin], row_edges[row_bin + 1]
            c0, c1 = col_edges[col_bin], col_edges[col_bin + 1]
            if r0 == r1 or c0 == c1:
                continue
            block = scores[r0:r1, c0:c1]
            local = int(np.argmax(block))
            local_row, local_col = np.unravel_index(local, block.shape)
            anchors.add((int(r0 + local_row), int(c0 + local_col)))
    return anchors


def _sweep_candidates(probability: np.ndarray, length: int) -> list[Candidate]:
    if probability.size > 250_000:
        return _sampled_sweep_candidates(probability, length)
    rows, cols = probability.shape
    found: dict[tuple[int, ...], Candidate] = {}
    for width in _useful_widths(length):
        base = _snake_template(length, width)
        for template in _template_transforms(base):
            height = int(template[:, 0].max()) + 1
            box_width = int(template[:, 1].max()) + 1
            if height > rows or box_width > cols:
                continue
            score_grid = np.zeros((rows - height + 1, cols - box_width + 1), dtype=float)
            for dr, dc in template:
                score_grid += probability[dr : dr + score_grid.shape[0], dc : dc + score_grid.shape[1]]
            for anchor_row, anchor_col in _promising_anchors(score_grid):
                coords = template + np.array([anchor_row, anchor_col], dtype=np.int16)
                path = tuple(
                    (coords[:, 0].astype(np.int64) * cols + coords[:, 1]).astype(int).tolist()
                )
                key = _canonical(path)
                score = float(score_grid[anchor_row, anchor_col])
                candidate = Candidate(path=path, score=score, source="sweep")
                if key not in found or found[key].score < score:
                    found[key] = candidate
    return list(found.values())


def _sampled_sweep_candidates(probability: np.ndarray, length: int) -> list[Candidate]:
    """Generate sweep routes from sampled anchors on very large rasters.

    Exhaustively scoring every template translation is useful on small and
    medium grids but scales linearly in the number of cells for every path
    template. Above 250,000 cells, templates are instead centered near
    probability-separated and geographically spaced seeds, with a local
    anchor neighborhood. This keeps route generation approximately independent
    of raster area after the initial seed selection.
    """

    rows, cols = probability.shape
    found: dict[tuple[int, ...], Candidate] = {}
    seeds = _diverse_seeds(probability, length, count=36)
    seed_coords = np.array([divmod(seed, cols) for seed in seeds], dtype=int)
    offsets = np.array([(dr, dc) for dr in range(-2, 3) for dc in range(-2, 3)], dtype=int)
    for width in _useful_widths(length):
        base = _snake_template(length, width)
        for template in _template_transforms(base):
            height = int(template[:, 0].max()) + 1
            box_width = int(template[:, 1].max()) + 1
            if height > rows or box_width > cols:
                continue
            center = np.rint(template.mean(axis=0)).astype(int)
            anchors = seed_coords[:, None, :] - center + offsets[None, :, :]
            anchors = anchors.reshape(-1, 2)
            valid = (
                (anchors[:, 0] >= 0)
                & (anchors[:, 0] + height <= rows)
                & (anchors[:, 1] >= 0)
                & (anchors[:, 1] + box_width <= cols)
            )
            anchors = np.unique(anchors[valid], axis=0)
            if anchors.size == 0:
                continue
            values = probability[
                anchors[:, 0, None] + template[None, :, 0],
                anchors[:, 1, None] + template[None, :, 1],
            ].sum(axis=1)
            keep: set[int] = set()
            global_count = min(30, len(values))
            global_indices = (
                np.argpartition(values, -global_count)[-global_count:]
                if global_count < len(values)
                else np.arange(len(values))
            )
            keep.update(map(int, global_indices))
            row_bins = np.minimum(3, anchors[:, 0] * 4 // max(rows, 1))
            col_bins = np.minimum(3, anchors[:, 1] * 4 // max(cols, 1))
            for row_bin in range(4):
                for col_bin in range(4):
                    members = np.flatnonzero((row_bins == row_bin) & (col_bins == col_bin))
                    if members.size:
                        keep.add(int(members[np.argmax(values[members])]))
            for index in keep:
                anchor_row, anchor_col = map(int, anchors[index])
                coords = template + np.array([anchor_row, anchor_col], dtype=np.int16)
                path = tuple((coords[:, 0].astype(np.int64) * cols + coords[:, 1]).astype(int).tolist())
                key = _canonical(path)
                candidate = Candidate(path=path, score=float(values[index]), source="sampled sweep")
                if key not in found or found[key].score < candidate.score:
                    found[key] = candidate
    return list(found.values())


def _diverse_seeds(probability: np.ndarray, length: int, count: int = 28) -> list[int]:
    rows, cols = probability.shape
    separation = max(2, int(sqrt(length) / 3))
    seeds: list[int] = []
    blocked = np.zeros((rows, cols), dtype=bool)
    for node in np.argsort(probability.ravel())[::-1]:
        row, col = divmod(int(node), cols)
        if not blocked[row, col]:
            seeds.append(int(node))
            radius = separation - 1
            blocked[
                max(0, row - radius) : min(rows, row + radius + 1),
                max(0, col - radius) : min(cols, col + radius + 1),
            ] = True
            if len(seeds) == count:
                break
    # Ensure broad geographic coverage even when most probability lies in one mode.
    for row in np.linspace(0, rows - 1, 5, dtype=int):
        for col in np.linspace(0, cols - 1, 5, dtype=int):
            seeds.append(int(row * cols + col))
    return list(dict.fromkeys(seeds))


def _beam_candidates(
    probability: np.ndarray, length: int, beam_width: int = 18, returns_per_seed: int = 3
) -> list[Candidate]:
    """Grow paths from both endpoints, retaining diverse high-value partial routes."""

    shape = probability.shape
    flat = probability.ravel()
    mean_probability = float(flat.mean())
    neighbor_cache: dict[int, list[int]] = {}

    def neighbors(node: int) -> list[int]:
        if node not in neighbor_cache:
            neighbor_cache[node] = _neighbor_ids(node, shape)
        return neighbor_cache[node]

    completed: dict[tuple[int, ...], Candidate] = {}
    for seed in _diverse_seeds(probability, length):
        # Entries are (ranking value, true score, path, used cells).
        beam: list[tuple[float, float, tuple[int, ...], frozenset[int]]] = [
            (float(flat[seed]), float(flat[seed]), (seed,), frozenset((seed,)))
        ]
        for _ in range(1, length):
            expanded: list[tuple[float, float, tuple[int, ...], frozenset[int]]] = []
            signatures: set[tuple[int, int, int]] = set()
            for _, score, path, used in beam:
                moves: list[tuple[int, int]] = []
                moves.extend((0, node) for node in neighbors(path[0]) if node not in used)
                moves.extend((1, node) for node in neighbors(path[-1]) if node not in used)
                # Limit branching to the best moves per partial route.
                moves.sort(key=lambda item: float(flat[item[1]]), reverse=True)
                for side, node in moves[:8]:
                    new_path = (node,) + path if side == 0 else path + (node,)
                    new_used = used | {node}
                    new_score = score + float(flat[node])
                    onward = [n for n in neighbors(node) if n not in new_used]
                    lookahead = max((float(flat[n]) for n in onward), default=-1.0)
                    accessibility = len(onward) * mean_probability * 0.03
                    ranking = new_score + 0.65 * max(lookahead, 0.0) + accessibility
                    signature = (new_path[0], new_path[-1], hash(new_used))
                    if signature not in signatures:
                        signatures.add(signature)
                        expanded.append((ranking, new_score, new_path, new_used))
            if not expanded:
                beam = []
                break
            expanded.sort(key=lambda state: state[0], reverse=True)
            beam = expanded[:beam_width]
        for _, score, path, _ in sorted(beam, key=lambda state: state[1], reverse=True)[:returns_per_seed]:
            key = _canonical(path)
            completed[key] = Candidate(path=path, score=score, source="beam")
    return list(completed.values())


def generate_candidates(
    probability: np.ndarray,
    length: int,
    forbid_isolated_holes: bool = False,
) -> list[Candidate]:
    """Generate a diverse library of valid fixed-length routes.

    When ``forbid_isolated_holes`` is true, discard any single route whose
    footprint surrounds an unsearched cell on all four orthogonal sides.
    ``plan_from_candidates`` can additionally prevent holes formed jointly by
    several otherwise hole-free routes.
    """

    if not 1 <= length <= probability.size:
        raise ValueError("length must be between 1 and the number of cells")
    candidates = _sweep_candidates(probability, length)
    candidates.extend(_beam_candidates(probability, length))
    unique: dict[tuple[int, ...], Candidate] = {}
    for candidate in candidates:
        key = _canonical(candidate.path)
        if key not in unique or candidate.score > unique[key].score:
            unique[key] = candidate
    result = sorted(unique.values(), key=lambda candidate: candidate.score, reverse=True)
    if forbid_isolated_holes:
        result = [
            candidate
            for candidate in result
            if not isolated_uncovered_cells([candidate.path], probability.shape)
        ]
    for candidate in result:
        validate_paths([candidate.path], probability.shape, length)
    return result


def _candidate_greedy(
    candidates: Sequence[Candidate],
    drones: int,
    shape: tuple[int, int] | None = None,
    forbid_isolated_holes: bool = False,
) -> list[int]:
    selected: list[int] = []
    used: set[int] = set()
    for index, candidate in enumerate(candidates):
        if used.isdisjoint(candidate.path):
            if forbid_isolated_holes:
                if shape is None:
                    raise ValueError("shape is required when isolated holes are forbidden")
                proposed_paths = [candidates[chosen].path for chosen in selected]
                proposed_paths.append(candidate.path)
                if isolated_uncovered_cells(proposed_paths, shape):
                    continue
            selected.append(index)
            used.update(candidate.path)
            if len(selected) == drones:
                return selected
    return selected


def _translated_candidates(
    probability: np.ndarray,
    selected_paths: Sequence[Sequence[int]],
    radius: int,
) -> list[Candidate]:
    """Generate nearby translations of incumbent paths for master refinement.

    Initial route generation intentionally keeps only a small number of strong
    anchors per template.  That is efficient for one route, but coordinated
    packing can need a slightly lower-scoring translation that fits tightly
    beside another route.  Enriching around the incumbent supplies those
    columns without enumerating every translation of every template.
    """

    rows, cols = probability.shape
    flat = probability.ravel()
    translated: dict[tuple[int, ...], Candidate] = {}
    for path in selected_paths:
        coords = np.array([divmod(int(node), cols) for node in path], dtype=int)
        for row_shift in range(-radius, radius + 1):
            for col_shift in range(-radius, radius + 1):
                if row_shift == 0 and col_shift == 0:
                    continue
                shifted = coords + np.array([row_shift, col_shift])
                if (
                    shifted[:, 0].min() < 0
                    or shifted[:, 0].max() >= rows
                    or shifted[:, 1].min() < 0
                    or shifted[:, 1].max() >= cols
                ):
                    continue
                route = tuple((shifted[:, 0] * cols + shifted[:, 1]).astype(int).tolist())
                key = _canonical(route)
                translated[key] = Candidate(
                    path=route,
                    score=float(flat[list(route)].sum()),
                    source="translation refinement",
                )
    return list(translated.values())


def _solve_candidate_master(
    candidates: Sequence[Candidate],
    shape: tuple[int, int],
    drones: int,
    time_limit: float,
    random_seed: int,
    forbid_isolated_holes: bool,
) -> tuple[list[int], str, float]:
    """Solve one set-packing master and return indices, status, and bound."""

    if drones == 1:
        eligible = [
            index
            for index, candidate in enumerate(candidates)
            if not forbid_isolated_holes
            or not isolated_uncovered_cells([candidate.path], shape)
        ]
        if not eligible:
            raise RuntimeError("candidate library contains no hole-free route")
        selected = max(eligible, key=lambda index: candidates[index].score)
        return [selected], "OPTIMAL", candidates[selected].score

    model = _cp_model.CpModel()
    choose = [model.new_bool_var(f"route_{index}") for index in range(len(candidates))]
    by_cell: dict[int, list[int]] = {}
    for index, candidate in enumerate(candidates):
        for node in candidate.path:
            by_cell.setdefault(node, []).append(index)
    model.add(sum(choose) == drones)
    for covering in by_cell.values():
        if len(covering) > 1:
            model.add(sum(choose[index] for index in covering) <= 1)
    if forbid_isolated_holes:
        rows, cols = shape
        covered: dict[int, _cp_model.IntVar] = {}
        for node, covering in by_cell.items():
            variable = model.new_bool_var(f"covered_{node}")
            model.add(variable == sum(choose[index] for index in covering))
            covered[node] = variable
        for row in range(1, rows - 1):
            for col in range(1, cols - 1):
                node = row * cols + col
                neighbors = (node - cols, node + cols, node - 1, node + 1)
                # If any neighbor can never be covered by the library, this
                # cell cannot become an isolated hole.
                if all(neighbor in covered for neighbor in neighbors):
                    model.add(
                        sum(covered[neighbor] for neighbor in neighbors)
                        - 4 * covered.get(node, 0)
                        <= 3
                    )
    scale = 10**12
    rewards = [int(round(candidate.score * scale)) for candidate in candidates]
    model.maximize(sum(reward * variable for reward, variable in zip(rewards, choose)))
    greedy_hint = set(
        _candidate_greedy(candidates, drones, shape, forbid_isolated_holes)
    )
    if len(greedy_hint) == drones:
        for index, variable in enumerate(choose):
            model.add_hint(variable, int(index in greedy_hint))
    solver = _cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_search_workers = 8
    solver.parameters.random_seed = int(random_seed)
    status_code = solver.solve(model)
    raw_status = solver.status_name(status_code)
    if status_code not in (_cp_model.OPTIMAL, _cp_model.FEASIBLE):
        selected = list(greedy_hint)
        if len(selected) != drones:
            raise RuntimeError("candidate library does not contain enough disjoint routes")
        return selected, f"{raw_status}; greedy fallback", float("nan")
    selected = [index for index, variable in enumerate(choose) if solver.value(variable)]
    return selected, raw_status, float(solver.best_objective_bound / scale)


def plan_from_candidates(
    probability: np.ndarray,
    candidates: Sequence[Candidate],
    drones: int,
    length: int,
    time_limit: float = 12.0,
    random_seed: int = 2026,
    refinement_rounds: int = 3,
    translation_radius: int = 3,
    forbid_isolated_holes: bool = False,
) -> PlanResult:
    """Select disjoint routes and iteratively enrich around the incumbent.

    ``time_limit`` applies to each candidate-master solve.  The returned bound
    and status apply only to the final enriched route library, not to all
    mathematically possible grid paths.  ``forbid_isolated_holes`` adds local
    coverage constraints that prevent an unsearched interior cell from having
    all four orthogonal neighbors searched.
    """

    if drones * length > probability.size:
        raise ValueError("the requested disjoint coverage exceeds the grid")
    started = perf_counter()
    working = list(candidates)
    known = {_canonical(candidate.path) for candidate in working}
    selected, raw_status, candidate_bound = _solve_candidate_master(
        working,
        probability.shape,
        drones,
        time_limit,
        random_seed,
        forbid_isolated_holes,
    )
    for refinement in range(refinement_rounds):
        incumbent_paths = [working[index].path for index in selected]
        additions = []
        for candidate in _translated_candidates(probability, incumbent_paths, translation_radius):
            key = _canonical(candidate.path)
            if key not in known:
                known.add(key)
                additions.append(candidate)
        if not additions:
            break
        working.extend(additions)
        working.sort(key=lambda candidate: candidate.score, reverse=True)
        selected, raw_status, candidate_bound = _solve_candidate_master(
            working,
            probability.shape,
            drones,
            time_limit,
            random_seed + refinement + 1,
            forbid_isolated_holes,
        )
    paths = [list(working[index].path) for index in selected]
    validate_paths(paths, probability.shape, length)
    if forbid_isolated_holes and isolated_uncovered_cells(paths, probability.shape):
        raise RuntimeError("solver returned a plan containing an isolated uncovered cell")
    score = path_score(probability, paths)
    global_bound = float(np.sort(probability.ravel())[-drones * length :].sum())
    candidate_gap = (
        max(0.0, candidate_bound - score) / candidate_bound
        if np.isfinite(candidate_bound) and candidate_bound > 0
        else float("nan")
    )
    if raw_status in {"OPTIMAL", "FEASIBLE"}:
        status = f"{raw_status} (enriched candidate library)"
    else:
        status = raw_status
    return PlanResult(
        paths=paths,
        score=score,
        status=status,
        runtime_seconds=perf_counter() - started,
        candidate_bound=candidate_bound,
        candidate_gap=candidate_gap,
        global_relaxation_bound=global_bound,
        candidate_count=len(working),
    )


def greedy_endpoint_plan(probability: np.ndarray, drones: int, length: int) -> list[list[int]]:
    """Simple sequential endpoint-greedy baseline, similar in spirit to the blog attempt."""

    flat = probability.ravel()
    neighbors = [_neighbor_ids(node, probability.shape) for node in range(flat.size)]
    globally_used: set[int] = set()
    paths: list[list[int]] = []
    for _ in range(drones):
        starts = [node for node in np.argsort(flat)[::-1] if int(node) not in globally_used]
        if not starts:
            break
        path = [int(starts[0])]
        used = {path[0]}
        while len(path) < length:
            moves: list[tuple[float, int, int]] = []
            for side, endpoint in ((0, path[0]), (1, path[-1])):
                for node in neighbors[endpoint]:
                    if node not in globally_used and node not in used:
                        moves.append((float(flat[node]), side, node))
            if not moves:
                raise RuntimeError("greedy baseline became trapped before using its budget")
            _, side, node = max(moves)
            path.insert(0, node) if side == 0 else path.append(node)
            used.add(node)
        paths.append(path)
        globally_used.update(path)
    validate_paths(paths, probability.shape, length)
    return paths


def solve_exact_small(
    probability: np.ndarray,
    drones: int,
    length: int,
    time_limit: float = 60.0,
) -> PlanResult:
    """Solve the full time-indexed model; intended only for small grids."""

    if probability.size > 144:
        raise ValueError("exact model is intentionally limited to at most 144 cells")
    started = perf_counter()
    nodes = range(probability.size)
    model = _cp_model.CpModel()
    visit = {
        (drone, step, node): model.new_bool_var(f"x_{drone}_{step}_{node}")
        for drone in range(drones)
        for step in range(length)
        for node in nodes
    }
    for drone in range(drones):
        for step in range(length):
            model.add(sum(visit[drone, step, node] for node in nodes) == 1)
    for node in nodes:
        model.add(sum(visit[drone, step, node] for drone in range(drones) for step in range(length)) <= 1)
    neighbors = [_neighbor_ids(node, probability.shape) for node in nodes]
    for drone in range(drones):
        for step in range(1, length):
            for node in nodes:
                model.add(visit[drone, step, node] <= sum(visit[drone, step - 1, prior] for prior in neighbors[node]))
    # Remove interchangeable-drone symmetry by ordering start-cell IDs.
    starts = []
    for drone in range(drones):
        start = model.new_int_var(0, probability.size - 1, f"start_{drone}")
        model.add(start == sum(node * visit[drone, 0, node] for node in nodes))
        starts.append(start)
    for drone in range(drones - 1):
        model.add(starts[drone] < starts[drone + 1])
    scale = 10**12
    reward = np.rint(probability.ravel() * scale).astype(np.int64)
    model.maximize(
        sum(int(reward[node]) * visit[drone, step, node] for drone in range(drones) for step in range(length) for node in nodes)
    )
    solver = _cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_search_workers = 8
    solver.parameters.random_seed = 2026
    status_code = solver.solve(model)
    if status_code not in (_cp_model.OPTIMAL, _cp_model.FEASIBLE):
        raise RuntimeError(f"exact solver returned {solver.status_name(status_code)}")
    paths: list[list[int]] = []
    for drone in range(drones):
        path = []
        for step in range(length):
            path.append(next(node for node in nodes if solver.value(visit[drone, step, node])))
        paths.append(path)
    validate_paths(paths, probability.shape, length)
    score = path_score(probability, paths)
    bound = float(solver.best_objective_bound / scale)
    global_bound = float(np.sort(probability.ravel())[-drones * length :].sum())
    return PlanResult(
        paths=paths,
        score=score,
        status=solver.status_name(status_code),
        runtime_seconds=perf_counter() - started,
        candidate_bound=bound,
        candidate_gap=max(0.0, bound - score) / bound if bound > 0 else 0.0,
        global_relaxation_bound=global_bound,
        candidate_count=0,
    )


def plot_surface(
    probability: np.ndarray,
    ax: plt.Axes | None = None,
    title: str = "Probability surface",
) -> plt.Axes:
    """Plot the probability surface on the original 0--10 coordinate scale."""

    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 5.5))
    image = ax.contourf(
        np.linspace(0, 10, probability.shape[1]),
        np.linspace(0, 10, probability.shape[0]),
        probability * probability.size,
        levels=16,
        cmap="magma_r",
    )
    ax.set(title=title, xlabel="x", ylabel="y", aspect="equal")
    plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="relative probability (mean = 1)")
    return ax


def plot_paths(
    probability: np.ndarray,
    paths: Sequence[Sequence[int]],
    ax: plt.Axes | None = None,
    title: str = "Coordinated search paths",
) -> plt.Axes:
    """Overlay ordered drone routes on the probability surface."""

    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 5.5))
    plot_surface(probability, ax=ax, title=title)
    colors = plt.colormaps["tab10"]
    rows, cols = probability.shape
    for drone, path in enumerate(paths):
        coordinates = np.array([divmod(int(node), cols) for node in path])
        x = coordinates[:, 1] * 10 / (cols - 1)
        y = coordinates[:, 0] * 10 / (rows - 1)
        line = ax.plot(x, y, color=colors(drone % 10), linewidth=1.7, label=f"drone {drone + 1}")[0]
        line.set_path_effects([patheffects.Stroke(linewidth=3.2, foreground="white"), patheffects.Normal()])
        ax.scatter(x[0], y[0], s=38, color=colors(drone % 10), edgecolor="white", linewidth=0.8, zorder=5)
        ax.scatter(x[-1], y[-1], s=48, marker="X", color=colors(drone % 10), edgecolor="white", linewidth=0.8, zorder=5)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9, ncol=2)
    return ax


def plan_search(probability, drones, length, time_limit=12.0, random_seed=2026,
                refinement_rounds=3, translation_radius=3, forbid_isolated_holes=False):
    """Choose ``drones`` disjoint paths of ``length`` cells on a probability grid.

    Generates a library of sweep and beam routes, then packs the best
    non-overlapping set. ``time_limit`` is seconds for each packing solve.
    Returns a PlanResult. Paths are flat cell ids, row-major.
    """
    candidates = generate_candidates(
        probability, length, forbid_isolated_holes=forbid_isolated_holes,
    )
    return plan_from_candidates(
        probability,
        candidates,
        drones,
        length,
        time_limit=time_limit,
        random_seed=random_seed,
        refinement_rounds=refinement_rounds,
        translation_radius=translation_radius,
        forbid_isolated_holes=forbid_isolated_holes,
    )



def __getattr__(name):
    """Lazy `av_solv` so importing this module does not require PuLP."""
    if name == "av_solv":
        solvers = pulp.listSolvers(onlyAvailable=True)
        globals()["av_solv"] = solvers
        return solvers
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")