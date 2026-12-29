import sys
from dataclasses import asdict, dataclass
from itertools import product

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from adapt_qz import offset
from baselines import RESULTS, WINDOWS_S
from cnn_experiments import SEEDS
from compare_cnn import UNUSUAL_STATION
from evaluation import bootstrap_mean
from prediction_intervals import load_records

# Costs are relative to one missed strong earthquake, which costs 1. They are illustrative, not measured.
MAIN_STRONG = 4.5
MAIN_FALSE_ALARM = 0.2
MAIN_DELAY = 0.05
FALSE_ALARM_COSTS = [0.1, 0.2, 0.5]
DELAY_COSTS = [0, 0.02, 0.05, 0.1, 0.2]
THRESHOLDS = np.array([0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, np.inf])
FOLDS = 5
PROBABILITY_BINS = [0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1]
RULES = {'adaptive': WINDOWS_S, 'only at 1 s': [1], 'only at 2 s': [2], 'only at 3 s': [3], 'never': []}

RULE_TABLE = RESULTS / 'alert_timing_rules.csv'
VALIDATION_TABLE = RESULTS / 'alert_timing_validation.csv'
FINAL_TABLE = RESULTS / 'alert_timing_final.csv'
CALIBRATION_TABLE = RESULTS / 'alert_timing_calibration.csv'


@dataclass(frozen=True)
class Scenario:
    strong: float = MAIN_STRONG
    false_alarm: float = MAIN_FALSE_ALARM
    delay: float = MAIN_DELAY
    without_station: str = ''


SCENARIOS = [Scenario(false_alarm=false_alarm, delay=delay) for false_alarm, delay in product(FALSE_ALARM_COSTS, DELAY_COSTS)]
SCENARIOS += [Scenario(strong=4.0), Scenario(without_station=UNUSUAL_STATION)]


def cnn_predictions(records, seed):
    return records[[f'CNN_{seconds}s_seed{seed}' for seconds in WINDOWS_S]].to_numpy()


def fit_calibration(prediction, strong):
    """One logistic curve per window that turns a magnitude into the probability of a strong earthquake."""
    curves = [LogisticRegression(C=100).fit(column[:, None], strong) for column in prediction.T]
    return np.array([[curve.intercept_[0], curve.coef_[0, 0]] for curve in curves])


def probabilities(calibration, prediction):
    return 1 / (1 + np.exp(-(calibration[:, 0] + calibration[:, 1] * prediction)))


def alert_seconds(probability, thresholds):
    """The first second at which the probability reaches its threshold, or 0 without an alert."""
    reached = probability >= np.asarray(thresholds)
    return np.where(reached.any(axis=1), np.array(WINDOWS_S)[reached.argmax(axis=1)], 0)


def costs(seconds, strong, scenario):
    """A miss costs 1. A correct alert costs only the seconds waited after the first one."""
    alert = seconds > 0
    return np.where(alert, np.where(strong, scenario.delay * (seconds - WINDOWS_S[0]), scenario.false_alarm),
                    np.asarray(strong, dtype=float))


def outcomes(probability, strong):
    """Misses, false alarms and total waiting for every combination of thresholds. They do not depend on the costs."""
    silent = (probability.T[:, None] < THRESHOLDS[None, :, None]).astype(float)

    def still_silent(chosen):
        """Records without an alert after 1, 2 and 3 s, for every combination."""
        first, second, third = silent[:, :, chosen]
        both = first[:, None] * second[None]
        shape = (len(THRESHOLDS),) * 3
        return (np.broadcast_to(first.sum(axis=1)[:, None, None], shape),
                np.broadcast_to(both.sum(axis=2)[:, :, None], shape), both @ third.T)

    after_1, after_2, missed = still_silent(strong)
    false_alarms = (~strong).sum() - still_silent(~strong)[-1]
    # Every strong record that is alerted later waits one second for each window in which it stayed silent.
    waiting = (after_1 - missed) + (after_2 - missed)
    return np.stack([missed, false_alarms, waiting], axis=-1).reshape(-1, 3)


def cheapest_thresholds(table, scenario, allowed):
    """Thresholds with the lowest cost when alerts are possible only at the allowed seconds."""
    combinations = np.array(list(product(THRESHOLDS, repeat=len(WINDOWS_S))))
    closed = [index for index, seconds in enumerate(WINDOWS_S) if seconds not in allowed]
    possible = np.isinf(combinations[:, closed]).all(axis=1)
    total = table @ [1, scenario.false_alarm, scenario.delay]
    return combinations[np.where(possible, total, np.inf).argmin()]


def usable(records, scenario):
    return records[records['station'] != scenario.without_station]


def learn(records, scenarios, seed):
    """Calibration and thresholds for scenarios that share the same magnitude limit and stations."""
    records = usable(records, scenarios[0])
    strong = (records['magnitude'] >= scenarios[0].strong).to_numpy()
    prediction = cnn_predictions(records, seed)
    calibration = fit_calibration(prediction, strong)
    table = outcomes(probabilities(calibration, prediction), strong)
    return calibration, {(scenario, rule): cheapest_thresholds(table, scenario, allowed)
                         for scenario in scenarios for rule, allowed in RULES.items()}


def scenario_groups():
    groups = {}
    for scenario in SCENARIOS:
        groups.setdefault((scenario.strong, scenario.without_station), []).append(scenario)
    return groups.values()


def comparison(data, records, scenario, seconds):
    """`seconds` holds the alert times of each rule, one column per CNN seed."""
    strong = (records['magnitude'] >= scenario.strong).to_numpy()
    cost = {rule: np.mean([costs(column, strong, scenario) for column in times.T], axis=0) for rule, times in seconds.items()}
    rows = []
    for rule, times in seconds.items():
        alert = times > 0
        correct = times[strong][alert[strong]]
        row = {'data': data} | asdict(scenario) | {
            'rule': rule, 'n': len(records), 'n_strong': strong.sum(), 'cost': cost[rule].mean(),
            'found': alert[strong].mean(), 'false_alarms': alert[~strong].sum(axis=0).mean(),
            'mean_second': correct.mean() if len(correct) else np.nan}
        if rule != 'adaptive':
            difference = cost['adaptive'] - cost[rule]
            low, high = bootstrap_mean(difference, records['earthquake'].to_numpy())
            row |= {'adaptive_minus_rule': difference.mean(), 'low': low, 'high': high}
        rows.append(row)
    return rows


def cross_validated(validation):
    """Every validation record is judged by a rule learned from other earthquakes."""
    rows = []
    for scenarios in scenario_groups():
        records = usable(validation, scenarios[0]).reset_index(drop=True)
        times = {(scenario, rule): np.zeros((len(records), len(SEEDS)), dtype=int) for scenario in scenarios for rule in RULES}
        for known, new in GroupKFold(FOLDS).split(records, groups=records['earthquake']):
            for column, seed in enumerate(SEEDS):
                calibration, thresholds = learn(records.iloc[known], scenarios, seed)
                probability = probabilities(calibration, cnn_predictions(records.iloc[new], seed))
                for key, values in thresholds.items():
                    times[key][new, column] = alert_seconds(probability, values)
        for scenario in scenarios:
            rows += comparison('validation', records, scenario, {rule: times[scenario, rule] for rule in RULES})
    return pd.DataFrame(rows)


def rules_from(validation):
    rows = []
    for scenarios in scenario_groups():
        for seed in SEEDS:
            calibration, thresholds = learn(validation, scenarios, seed)
            curve = {f'{name}_{seconds}s': calibration[index, position] for index, seconds in enumerate(WINDOWS_S)
                     for position, name in enumerate(['intercept', 'slope'])}
            rows += [asdict(scenario) | {'rule': rule, 'seed': seed} | curve
                     | {f'threshold_{seconds}s': value for seconds, value in zip(WINDOWS_S, values)}
                     for (scenario, rule), values in thresholds.items()]
    return pd.DataFrame(rows)


def saved_rules():
    """The frozen rules: {(scenario, rule, seed): (calibration, thresholds)}."""
    rules = {}
    for row in pd.read_csv(RULE_TABLE, keep_default_na=False).to_dict('records'):
        scenario = Scenario(row['strong'], row['false_alarm'], row['delay'], row['without_station'])
        calibration = np.array([[row[f'intercept_{seconds}s'], row[f'slope_{seconds}s']] for seconds in WINDOWS_S])
        rules[scenario, row['rule'], row['seed']] = calibration, [float(row[f'threshold_{seconds}s']) for seconds in WINDOWS_S]
    return rules


def apply_rules(data, records, rules, scenarios=SCENARIOS):
    rows = []
    for scenario in scenarios:
        seconds = {rule: np.column_stack([
            alert_seconds(probabilities(rules[scenario, rule, seed][0], cnn_predictions(records, seed)),
                          rules[scenario, rule, seed][1]) for seed in SEEDS]) for rule in RULES}
        rows += comparison(data, records, scenario, seconds)
    return rows


def calibration_table(data, records, rules):
    """Mean probability against the share of strong earthquakes, all CNN seeds together."""
    parts = []
    for seed in SEEDS:
        probability = probabilities(rules[Scenario(), 'adaptive', seed][0], cnn_predictions(records, seed))
        parts += [pd.DataFrame({'seconds': seconds, 'probability': column, 'strong': records['magnitude'] >= MAIN_STRONG})
                  for seconds, column in zip(WINDOWS_S, probability.T)]
    values = pd.concat(parts)
    bins = pd.cut(values['probability'], PROBABILITY_BINS, include_lowest=True).rename('bin')
    table = values.groupby(['seconds', bins], observed=True).agg(
        n=('strong', 'size'), probability=('probability', 'mean'), strong=('strong', 'mean')).reset_index()
    return table.assign(n=table['n'] / len(SEEDS), data=data)


def with_local_offsets(earlier, later):
    """Each window and each CNN seed gets the offset learned from the earlier QZ records."""
    columns = [f'CNN_{seconds}s_seed{seed}' for seconds in WINDOWS_S for seed in SEEDS]
    return later.assign(**{column: offset(earlier[column], earlier['magnitude'])(later[column]) for column in columns})


def show(table):
    main = table[(table['strong'] == MAIN_STRONG) & (table['false_alarm'] == MAIN_FALSE_ALARM)
                 & (table['delay'] == MAIN_DELAY) & (table['without_station'] == '')]
    print(main.round(4).to_string(index=False))


def validation_step():
    """Chooses and saves the rules. Test and QZ are not read."""
    validation = pd.read_csv(RESULTS / 'final_predictions_validation.csv')
    rules_from(validation).round(6).to_csv(RULE_TABLE, index=False)
    table = cross_validated(validation)
    table.round(6).to_csv(VALIDATION_TABLE, index=False)
    show(table)


def final_step():
    """Scores the saved rules on the test part and QZ, once."""
    if FINAL_TABLE.exists():
        raise SystemExit(f'already scored, not repeated: {FINAL_TABLE}')
    rules = saved_rules()
    _, test, _, earlier, later = load_records()
    local = with_local_offsets(earlier, later)
    table = pd.DataFrame(apply_rules('STEAD test', test, rules)
                         + apply_rules('QZ mb from 2025', later, rules, [Scenario()])
                         + apply_rules('QZ mb from 2025, offset', local, rules, [Scenario()]))
    table.round(6).to_csv(FINAL_TABLE, index=False)
    pd.concat([calibration_table('STEAD test', test, rules), calibration_table('QZ mb from 2025, offset', local, rules)]
              ).round(6).to_csv(CALIBRATION_TABLE, index=False)
    show(table)


if __name__ == '__main__':
    {'validation': validation_step, 'final': final_step}[sys.argv[1]]()
