from pyomo.environ import value
import numpy as np
import pandas as pd
from pyomo.environ import (ConcreteModel, Constraint, Objective, Param, Set,
                           Var, minimize, Expression, Suffix, NonNegativeReals)
from pyomo.opt import SolverFactory

import logging
logging.getLogger('pyomo.core').setLevel(logging.ERROR)



# A function to calibrate the penalty weights for scenarios where substitution is allowed

def estimate_baseline_cost_and_penalty(io, dist_matrix_base, coi, kfactor, log_costs, op_factor, trade_flex, si):


    # Sectoral cost spent on transportation under no substitution scenario
    # This part estimates the logistical costs spent on transportation per region,sector

    df_disimp, df_xdis, df_transport_cost, base_objective, df_xbase = solve_mria_transport(
        io,
        dist_matrix_base,
        coi,
        kfactor,
        log_costs,
        1,
        0,
        'baseline',
        {},
        {}
    )


    # Baseline output
    baseline_x = df_xdis.copy()

    # Baseliene transportation cost of each sector
    baseline_cost = df_transport_cost.to_dict()['value']

    # This steps estimates the shadow prices of the disaster import varibale which then will be used as penalty in the objective function

    df_disimp, df_xdis, df_transport_cost, base_objective, df_xbase, df_disimp_shadow = solve_mria_transport(
        io,
        dist_matrix_base,
        coi,
        kfactor,
        log_costs,
        op_factor,
        trade_flex,
        'disruption_shadow',
        baseline_cost,
        {}
    )

    # A dataframe of shadow prices 
    df_disimp_shadow_weights = df_disimp_shadow.copy()
    df_disimp_shadow_weights['shadow_price'] = (df_disimp_shadow['shadow_price'] * -1)*(1+si)

    # A dictionary of penalty for imports
    penalty_dict = df_disimp_shadow_weights.to_dict()['shadow_price']


    # Solve the model with baseline distance print objective value and sum of imports
    
    df_disimp, df_xdis, df_transport_cost, objective, df_xbase, df_vacoeff, baseline_cost_df, penalty_df = solve_mria_transport(
        io, dist_matrix_base, coi, kfactor, log_costs, op_factor,
        trade_flex, 'disruption_with_penalty', baseline_cost, penalty_dict
    )

    print('Baseline check')
    print('Objective value under baseline:', objective)
    print('Additional trade under baseline:', df_disimp.sum().sum())
    return baseline_cost, penalty_dict



# A function to create input dictionaries for the analysis

def create_dictionaries(io, dist_matrix, regions_all, coi, kfactor):

    # NUTS-2 regions within the country
    regions_coi = [r for r in regions_all if r.startswith(tuple(coi))]

    # Sectors for the analysis
    sectors_coi = list(io.index.get_level_values(1).unique()[:-2])

    # Z matrix from IO
    Z = io.loc[(regions_coi, sectors_coi), (regions_coi, sectors_coi)]

    # Z matrix to a dictionary
    Z_dict = {(r_region, r_sector, c_region, c_sector): value 
        for (r_region, r_sector), row in Z.iterrows()
        for (c_region, c_sector), value in row.items()
    }


    # Final demand
    fd = pd.DataFrame(io.loc[(regions_coi, sectors_coi), (slice(None), ['final_demand', 'exports'])].sum(axis = 1), 
                    columns = ['FinalD'])

    # Converting final demand to dictionary
    fd_dict = fd.to_dict()['FinalD']

    # Xbase
    xbase = pd.DataFrame(io.loc[(regions_coi, sectors_coi), :].sum(axis = 1), columns = ['Xbase'])

    # Converting xbase to dictionary
    xbase_dict = xbase.to_dict()['Xbase']

    # Value added
    va = pd.DataFrame(io.loc[('value_added', 'value_added'), (regions_coi, sectors_coi)])

    # Converting xbase to dictionary
    va_dict = va.to_dict()[('value_added', 'value_added')]

    # Imports from ports and ROE

    imports_dict = (
        io.loc[(slice(None), 'imports'), (regions_coi, sectors_coi)]
        .droplevel(1, axis=0)      
        .stack([0, 1], future_stack=True)             
        .to_dict()
    ) 


    dist_dict = dist_matrix.stack().to_dict()

    # Dictionary of sectoral kfactors
    kdict = kfactor['tht_mlneuros'].to_dict()

    return regions_coi, sectors_coi, xbase_dict, Z_dict, fd_dict, va_dict, imports_dict, dist_dict, kdict

# A function to convert tuple indexes to multi index df
def tuple_index_to_multiindex(df, index_names=None):

    out = df.copy()

    # Ensure the index is tuple-like
    tuples = [tuple(idx) if not isinstance(idx, tuple) else idx for idx in out.index]

    out.index = pd.MultiIndex.from_tuples(
        tuples,
        names=index_names
    )

    return out

# A function to solve MRIA model for a given distance matrix and constraints

def solve_mria_transport(io, dist_matrix, coi, kfactor, log_costs, 
                         op_factor, trade_flex, obj_name, 
                         baseline_cost, penalty):

    # Baseline distances
    # All the region NUTS, ports and ROE
    regions_all = list(io.index.get_level_values(0).unique())[:-1]

    # Creating necessary dictionaries for initialising the model
    regions_coi, sectors_coi, xbase_dict, Z_dict,fd_dict, va_dict, imports_dict, dist_dict, kdict = create_dictionaries(io, dist_matrix, regions_all, coi, kfactor)

    # Initialisin the model
    model = ConcreteModel()

    # Creating required sets

    # Regions and alias
    model.R = Set(initialize = regions_coi)
    model.Rb = Set(initialize= regions_coi)

    # Regions of imports
    model.Rimp = Set( initialize = set(regions_all) - set(regions_coi))

    # All regions
    model.Rall  = Set(initialize= regions_all)
    model.Rallb = Set(initialize= regions_all)


    # Sectors and alias
    model.S = Set(initialize = sectors_coi)
    model.Sb = Set(initialize= sectors_coi)

    # Creating Parameters
    # Baseline output from dictionary

    def xbase_init(model, R, S):
        return xbase_dict[R, S]

    model.Xbase = Param(model.R,model.S,initialize=xbase_init)


    # Baseline VA from the dictionary

    def vabase_init(model, R, S):
        return va_dict[R, S]

    model.VA_base = Param(model.R,model.S,initialize=vabase_init)


    # Baseline Final Demands

    def fd_init(model, R, S):
        return fd_dict[R, S]

    model.fd = Param(model.R,model.S,initialize=fd_init)

    # Distance between regions from dictionary

    def distance_init(model, Rall, Rallb):
        return dist_dict[Rall, Rallb]

    model.distance = Param(model.Rall,model.Rallb,initialize = distance_init)


    # Technical coefficients

    def A_init(model,Rb,Sb,R,S):

        if model.Xbase[R,S] == 0:
            return 0
        
        else:
            return Z_dict[Rb,Sb,R,S]/model.Xbase[R,S]
        
    model.A = Param(model.Rb,model.Sb,model.R,model.S,initialize = A_init)


    # VA coefficient

    def va_coeff_init(model,R,S):

        if model.Xbase[R,S] == 0:
            return 0
        
        else:
            return model.VA_base[R,S]/model.Xbase[R,S]

    model.va_coeff = Param(model.R,model.S,initialize = va_coeff_init)


    # Import coefficient

    def imp_coeff_init(model,Rimp,R,S):

        if model.Xbase[R,S] == 0:
            return 0
        
        else:
            return imports_dict[Rimp, R, S] /model.Xbase[R,S]

    model.imp_coeff = Param(model.Rimp, model.R,model.S,initialize = imp_coeff_init)


    # million Euros to Thousand tons conversion factor

    def kfactor_init(model, S):
        return kdict[S]

    model.kfactor = Param(model.S,initialize=kfactor_init)


    # Creating variables

    # Output variable

    def X_bounds_dis(model, R, S):
        return (0.0, (model.Xbase[R,S] * op_factor))

    def x_init_dis(model, R, S):
        return((model.Xbase[R,S]))
        
    model.Xdis = Var(model.R, model.S, bounds=X_bounds_dis, initialize=x_init_dis)


    # Trade variable

    def dis_imp_bounds(model, Rb, R, S):
        
        # No imports between same region
        if R == Rb:
            return 0
        
        # No change in trade of service sectors whihc doesn't use the corridor

        elif S in ['CI', 'CO', 'SE', 'TR']:
            return 0
        
        # Constrained by their initial trade
        else:
            return (0, trade_flex* sum(model.A[Rb,S,R,Sb] * model.Xbase[R,Sb] for Sb in model.Sb))


    model.disimp = Var(model.Rb, model.R, model.S, initialize = 0, bounds = dis_imp_bounds)


    # Creating expression

    def supply_expr(model,R,S):
        return (model.Xdis[R,S] + sum(model.disimp[Rb,R,S] for Rb in model.Rb))

    model.product_supply = Expression(model.R, model.S, rule=supply_expr)


    def demand_expr(model,R,S):
        return sum(model.A[R,S, Rb, Sb]*model.Xdis[Rb, Sb] for Rb in model.Rb for Sb in model.Sb) + model.fd[R,S] + sum(model.disimp[R,Rb,S] for Rb in model.Rb)

    model.product_demand = Expression(model.R, model.S, rule=demand_expr)

    # Constraint
    def demSup(model, R, S):

        return (
                # Supply of a product
                model.product_supply[R,S]
                ==
                # Demand for a product
                model.product_demand[R,S]
        )

    model.demSup = Constraint(model.R, model.S, rule=demSup)


    def transport_cost_expr(model, R, S):
        return (
            # Cost of inputs from other region
            sum(
                (log_costs.loc[2, 'Value'] * 2 +
                log_costs.loc[0, 'Value'] * model.distance[R, Rb])
                * model.A[Rb, Sb, R, S]
                * model.Xdis[R, S]
                * model.kfactor[Sb]*1000
                for Rb in model.Rb
                for Sb in model.Sb
            )
            # Cost of additional imports
            +
            sum(
                model.disimp[Rb, R, S]
                * model.kfactor[S]*1000
                * (
                    log_costs.loc[2, 'Value'] * 2 +
                    log_costs.loc[0, 'Value'] * model.distance[R, Rb]
                )
                for Rb in model.Rb
            )
            +
            sum(
                (
                    log_costs.loc[2, 'Value'] * 2 +
                    log_costs.loc[0, 'Value'] * model.distance[R, Rimp]
                )

                *model.imp_coeff[Rimp,R,S] * model.Xdis[R, S]
                *kfactor.tht_mlneuros.median() # using median k values for imports

                for Rimp in model.Rimp
            )

        )

    model.transport_cost = Expression(model.R, model.S, rule=transport_cost_expr)

    if obj_name == 'baseline':

        def objective_delivered_cost(model):
            return sum(model.va_coeff[R,S]*model.Xdis[R,S] + (model.transport_cost[R,S]/10**6) for R in model.R for S in model.S)
            

        model.objective = Objective(rule=objective_delivered_cost, sense=minimize)

        solver = SolverFactory('mosek')
        results = solver.solve(model, tee= False)
            
        # Import variable
        df_disimp = pd.DataFrame([(idx, value(model.disimp[idx])) for idx in model.disimp], columns=["index", "value"]).set_index("index")

        # Output
        df_xdis   = pd.DataFrame([(idx, value(model.Xdis[idx])) for idx in model.Xdis],   columns=["index", "value"]).set_index("index")

        # Transport cost
        df_transport_cost   = pd.DataFrame([(idx, value(model.transport_cost[idx])) for idx in model.transport_cost],   columns=["index", "value"]).set_index("index")

        # Baseline output
        df_xbase = pd.DataFrame([(idx, value(model.Xbase[idx])) for idx in model.Xbase], columns=["index", "value"]).set_index("index")
        
        base_objective = value(model.objective)

        return df_disimp, df_xdis, df_transport_cost, base_objective, df_xbase
    

    if obj_name == 'disruption_shadow':

        # Constraint fixing disimp to zero
        def fix_disimp_rule(model, rb, r, s):
            return model.disimp[rb, r, s] == 0

        model.fix_disimp = Constraint(model.Rb, model.R, model.S, rule=fix_disimp_rule)

        # Import duals
        model.dual = Suffix(direction=Suffix.IMPORT)

        # Penalty factor is introduced to correct the objective function
        # to replicate the result under no disruptions

        def objective_min_input_cost(model):
            return sum(
                ((model.Xbase[R, S]*model.va_coeff[R, S]) - (model.Xdis[R, S]*model.va_coeff[R, S]))
                + (model.transport_cost[R, S] - baseline_cost[R, S]) / 1e6
                for R in model.R
                for S in model.S
    )


        model.objective = Objective(
            rule=objective_min_input_cost,
            sense=minimize,
        )

    
        solver = SolverFactory('mosek')
        results = solver.solve(model, tee= False)
            
        # Import variable
        df_disimp = pd.DataFrame([(idx, value(model.disimp[idx])) for idx in model.disimp], columns=["index", "value"]).set_index("index")

        # Output
        df_xdis   = pd.DataFrame([(idx, value(model.Xdis[idx])) for idx in model.Xdis],   columns=["index", "value"]).set_index("index")

        # Transport cost
        df_transport_cost   = pd.DataFrame([(idx, value(model.transport_cost[idx])) for idx in model.transport_cost],   columns=["index", "value"]).set_index("index")

        # Baseline output
        df_xbase = pd.DataFrame([(idx, value(model.Xbase[idx])) for idx in model.Xbase], columns=["index", "value"]).set_index("index")
        
        base_objective = value(model.objective)

        # Shadow prices of trade variable
        df_disimp_shadow = pd.DataFrame([(idx, model.dual[model.fix_disimp[idx]]) for idx in model.fix_disimp],columns=["index", "shadow_price"]).set_index("index")
        
        return df_disimp, df_xdis, df_transport_cost, base_objective, df_xbase, df_disimp_shadow
    
    if obj_name == 'disruption_with_penalty':


        # Penalty factor is introduced to correct the objective function
        # to replicate the result under no disruptions

        def objective_min_input_cost(model):
            return (
                sum(
                    ((model.Xbase[R, S]*model.va_coeff[R, S]) - (model.Xdis[R, S]*model.va_coeff[R, S]))
                    + (model.transport_cost[R, S] - baseline_cost[R, S]) / 1e6
                    for R in model.R
                    for S in model.S
                )
                + sum(
                    model.disimp[Rb, R, S] * penalty[Rb, R, S]
                    for Rb in model.Rb
                    for R in model.R
                    for S in model.S
                )
            )

        model.objective = Objective(
            rule=objective_min_input_cost,
            sense=minimize,
        )

    

        solver = SolverFactory('mosek')
        results = solver.solve(model, tee= False)
            
        # Import variable
        df_disimp = pd.DataFrame([(idx, value(model.disimp[idx])) for idx in model.disimp], columns=["index", "value"]).set_index("index")
        df_disimp =     tuple_index_to_multiindex(df_disimp, index_names=None)

        # Output
        df_xdis   = pd.DataFrame([(idx, value(model.Xdis[idx])) for idx in model.Xdis],   columns=["index", "value"]).set_index("index")
        df_xdis  =     tuple_index_to_multiindex(df_xdis , index_names=None)

        # Transport cost
        df_transport_cost   = pd.DataFrame([(idx, value(model.transport_cost[idx])) for idx in model.transport_cost],   columns=["index", "value"]).set_index("index")
        df_transport_cost =     tuple_index_to_multiindex(df_transport_cost, index_names=None)

        # Baseline output
        df_xbase = pd.DataFrame([(idx, value(model.Xbase[idx])) for idx in model.Xbase], columns=["index", "value"]).set_index("index")
        df_xbase =     tuple_index_to_multiindex(df_xbase, index_names=None)

        # va coefficient
        df_vacoeff = pd.DataFrame([(idx, value(model.va_coeff[idx])) for idx in model.va_coeff], columns=["index", "value"]).set_index("index")
        df_vacoeff =     tuple_index_to_multiindex(df_vacoeff, index_names=None)

        base_objective = value(model.objective)

        # Df of baseline transport cost
        baseline_cost_df = pd.DataFrame.from_dict(baseline_cost, orient='index', columns=['value'])
        baseline_cost_df =     tuple_index_to_multiindex(baseline_cost_df, index_names=None)

        # Df of baseline transport cost
        penalty_df = pd.DataFrame.from_dict(penalty, orient='index', columns=['value'])
        penalty_df = tuple_index_to_multiindex(penalty_df, index_names=None)


        return df_disimp, df_xdis, df_transport_cost, base_objective, df_xbase, df_vacoeff, baseline_cost_df, penalty_df