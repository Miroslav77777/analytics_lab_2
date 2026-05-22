import os
import numpy as np

def run_analysis(k=1, P=100.0, C=60.0, alpha=0.2, print_details=True):
    # --- 1. Load Data ---
    csv_filename = f"sales_sku_{k:02d}.csv"
    if not os.path.exists(csv_filename):
        raise FileNotFoundError(f"Data file '{csv_filename}' not found.")
    
    # Load data using NumPy
    data = np.genfromtxt(csv_filename, delimiter=',', names=True, dtype=float)
    
    weeks = data['week'].astype(int)
    sales = data['sales']
    returns = np.nan_to_num(data['returns'])
    
    T = len(sales)
    
    # --- 2. Forecasting Methods ---
    # Naive Forecast
    forecast_naive = sales[-1]
    
    # Linear Trend (OLS)
    t_arr = np.arange(1, T + 1)
    slope, intercept = np.polyfit(t_arr, sales, 1)
    forecast_trend = slope * (T + 1) + intercept
    
    # Exponential Smoothing
    S = np.zeros(T)
    S[0] = sales[0]
    for i in range(1, T):
        S[i] = alpha * sales[i] + (1 - alpha) * S[i-1]
    forecast_ets = S[-1]
    
    # --- 3. Rolling Backtest ---
    pred_naive = np.zeros(T)
    pred_trend = np.zeros(T)
    pred_ets = np.zeros(T)
    
    for t in range(2, T + 1):
        idx = t - 1
        # Naive
        pred_naive[idx] = sales[idx - 1]
        
        # ETS
        S_roll = np.zeros(t - 1)
        S_roll[0] = sales[0]
        for i in range(1, t - 1):
            S_roll[i] = alpha * sales[i] + (1 - alpha) * S_roll[i-1]
        pred_ets[idx] = S_roll[-1]
        
        # Linear Trend: forecast for t is based on OLS fit of weeks 1 to t-1
        if t >= 3:
            t_fit = np.arange(1, t)
            sales_fit = sales[:idx]
            slope_t, intercept_t = np.polyfit(t_fit, sales_fit, 1)
            pred_trend[idx] = slope_t * t + intercept_t
        else:
            pred_trend[idx] = np.nan
            
    # --- 3.5. Save Forecast Tables to CSV ---
    os.makedirs("forecasts", exist_ok=True)
    csv_forecast_path = os.path.join("forecasts", f"forecasts_sku_{k:02d}.csv")
    
    with open(csv_forecast_path, "w", encoding="utf-8") as f:
        f.write("week,actual_sales,naive_forecast,trend_forecast,ets_forecast\n")
        for idx in range(T):
            w = weeks[idx]
            act = sales[idx]
            
            naive_val = f"{pred_naive[idx]:.2f}" if idx >= 1 else "NaN"
            trend_val = f"{pred_trend[idx]:.2f}" if (idx >= 2 and not np.isnan(pred_trend[idx])) else "NaN"
            ets_val = f"{pred_ets[idx]:.2f}" if idx >= 1 else "NaN"
            
            f.write(f"{w},{int(act)},{naive_val},{trend_val},{ets_val}\n")
    if print_details:
        print(f"Таблица пошаговых прогнозов сохранена в {csv_forecast_path}")
            
    # Metrics
    def calc_metrics(actuals, predictions):
        valid = ~np.isnan(predictions)
        act = actuals[valid]
        pred = predictions[valid]
        mae = np.mean(np.abs(act - pred))
        mape = np.mean(np.abs(act - pred) / np.maximum(1.0, act)) * 100.0
        return mae, mape

    mae_naive, mape_naive = calc_metrics(sales[1:], pred_naive[1:])
    mae_ets, mape_ets = calc_metrics(sales[1:], pred_ets[1:])
    mae_trend, mape_trend = calc_metrics(sales[2:], pred_trend[2:]) # Starts at week 3
    
    # Common period metrics (weeks 3 to T)
    mae_naive_c, mape_naive_c = calc_metrics(sales[2:], pred_naive[2:])
    mae_ets_c, mape_ets_c = calc_metrics(sales[2:], pred_ets[2:])
    mae_trend_c, mape_trend_c = calc_metrics(sales[2:], pred_trend[2:])
    
    errors = {'Naive': mae_naive, 'Linear Trend': mae_trend, 'Exponential Smoothing': mae_ets}
    best_method = min(errors, key=errors.get)
    
    if best_method == 'Naive':
        D0_float = forecast_naive
    elif best_method == 'Linear Trend':
        D0_float = forecast_trend
    else:
        D0_float = forecast_ets
        
    D0 = round(D0_float)
    
    # --- 4. Stock Replenishment Optimization ---
    m = P - C
    max_sales = np.max(sales)
    q_max = int(np.ceil(1.5 * max_sales))
    q_grid = np.arange(0, q_max + 1)
    
    profits_grid = np.zeros_like(q_grid, dtype=float)
    for idx_q, q in enumerate(q_grid):
        sales_real = min(q, D0)
        leftover = max(q - D0, 0)
        profits_grid[idx_q] = sales_real * m - leftover * C
        
    best_q_idx = np.argmax(profits_grid)
    Q_opt = q_grid[best_q_idx]
    max_profit_baseline = profits_grid[best_q_idx]
    
    # --- 5. Scenario Analysis ---
    k_mod_3 = k % 3
    s1_coeff = 0.15 + 0.05 * k_mod_3
    s2_coeff = 0.10 + 0.05 * k_mod_3
    s3_coeff = 1.3 + 0.1 * k_mod_3
    
    D_S0 = D0
    D_S1 = int(round(D0 * (1.0 + s1_coeff)))
    D_S2 = int(round(D0 * (1.0 - s2_coeff)))
    
    sum_returns = np.sum(returns)
    sum_sales = np.sum(sales)
    r0 = sum_returns / sum_sales if sum_sales > 0 else 0.0
    r_S3 = r0 * s3_coeff
    D_S3 = int(round(D0 * (1.0 - r_S3)))
    
    scenarios = {
        'S0 (Базовый)': D_S0,
        'S1 (Рост спроса)': D_S1,
        'S2 (Падение спроса)': D_S2,
        'S3 (Рост возвратов)': D_S3
    }
    
    scenario_results = []
    for sc_name, sc_D in scenarios.items():
        sales_real = min(Q_opt, sc_D)
        leftover = max(Q_opt - sc_D, 0)
        profit = sales_real * m - leftover * C
        scenario_results.append({
            'name': sc_name,
            'demand': sc_D,
            'sales_real': sales_real,
            'leftover': leftover,
            'profit': profit
        })
        
    profit_S0 = scenario_results[0]['profit']
    for res in scenario_results:
        res['loss_vs_s0'] = profit_S0 - res['profit']
        
    # Determine best and worst scenarios to explicitly mark them
    profits = [res['profit'] for res in scenario_results]
    max_profit = max(profits)
    min_profit = min(profits)
    
    for res in scenario_results:
        notes = []
        if res['profit'] == max_profit:
            if "S0" in res['name']:
                notes.append("Лучший сценарий (Базовый)")
            else:
                notes.append("Максимальная прибыль (Дефицит)")
        if res['profit'] == min_profit:
            notes.append("Худший сценарий")
        if not notes:
            notes.append("Сниженная прибыль")
        res['note'] = " / ".join(notes)
        
    # --- 5.5. Save Scenario Tables to CSV ---
    csv_scenario_path = os.path.join("forecasts", f"scenarios_sku_{k:02d}.csv")
    with open(csv_scenario_path, "w", encoding="utf-8") as f:
        f.write("scenario,demand,sales,leftover,profit,loss_vs_s0,notes\n")
        for res in scenario_results:
            f.write(f"{res['name']},{res['demand']},{res['sales_real']},{res['leftover']},{res['profit']:.2f},{res['loss_vs_s0']:.2f},{res['note']}\n")
    if print_details:
        print(f"Таблица сценариев сохранена в {csv_scenario_path}")
        
    worst_scenario = min(scenario_results, key=lambda x: x['profit'])
    
    
    # --- 6. Print Results to Console ---
    if print_details:
        print("\n" + "="*80)
        print(f" РЕЗУЛЬТАТЫ РАСЧЕТОВ ЛАБОРАТОРНОЙ РАБОТЫ №2 (Вариант k = {k})")
        print("="*80)
        print(f"Параметры товара: Цена P = {P:.1f} руб. | Себестоимость C = {C:.1f} руб. | Маржа m = {m:.1f} руб.")
        
        print("\n1. ТАБЛИЦА ИСХОДНЫХ ДАННЫХ:")
        print("-" * 80)
        print(f"{'Неделя':<12} | {'Продажи (sales_t)':<20} | {'Возвраты (returns_t)':<20} | {'Доля возвратов':<15}")
        print("-" * 80)
        for w, s, r in zip(weeks, sales, returns):
            ret_rate = (r / s * 100) if s > 0 else 0.0
            print(f"Неделя {w:<5} | {int(s):<20} | {int(r):<20} | {ret_rate:.2f}%")
        print("-" * 80)
        print(f"{'Итого/Среднее':<12} | {int(sum_sales):<20} | {int(sum_returns):<20} | {r0*100:.2f}% (общая)")
        print("-" * 80)
        
        print("\n2. ТОЧЕЧНЫЕ ПРОГНОЗЫ НА НЕДЕЛЮ 13:")
        print(f" - Наивный прогноз: {int(forecast_naive)} ед.")
        print(f" - Линейный тренд (МНК): {forecast_trend:.2f} ед. (параметры: a = {intercept:.2f}, b = {slope:.2f})")
        print(f" - Эксп. сглаживание (ETS, alpha={alpha}): {forecast_ets:.2f} ед.")
        
        print("\n3. ОЦЕНКА КАЧЕСТВА ПРОГНОЗОВ (BACKTEST):")
        print("-" * 100)
        print(f"{'Метод прогноза':<25} | {'MAE (доступный)':<18} | {'MAPE (доступный)':<18} | {'MAE (3-12)':<12} | {'MAPE (3-12)':<12}")
        print("-" * 100)
        print(f"{'Наивный':<25} | {mae_naive:<18.2f} | {mape_naive:<17.2f}% | {mae_naive_c:<12.2f} | {mape_naive_c:.2f}%")
        print(f"{'Линейный тренд':<25} | {mae_trend:<18.2f} | {mape_trend:<17.2f}% | {mae_trend_c:<12.2f} | {mape_trend_c:.2f}%")
        print(f"{'Экспоненциальное':<25} | {mae_ets:<18.2f} | {mape_ets:<17.2f}% | {mae_ets_c:<12.2f} | {mape_ets_c:.2f}%")
        print("-" * 100)
        print(f"Лучший метод на истории: {best_method}")
        print(f"Принятый базовый спрос D0 = {D0} ед. (на основе {best_method})")
        
        print("\n4. ОПТИМАЛЬНЫЙ ОБЪЕМ ПОПОЛНЕНИЯ ЗАПАСА Q:")
        print(f" - Оптимальный объем Q* = {Q_opt} ед.")
        print(f" - Максимальная ожидаемая прибыль в базовом сценарии (S0): {max_profit_baseline:.2f} руб.")
        
        print("\n5. ТАБЛИЦА СЦЕНАРНОГО АНАЛИЗА (Q* = {0}):".format(Q_opt))
        print("-" * 115)
        print(f"{'Сценарий':<25} | {'Спрос D':<10} | {'Продажи (sales)':<18} | {'Остаток (leftover)':<18} | {'Прибыль':<15} | {'Потери к S0':<15}")
        print("-" * 115)
        for res in scenario_results:
            print(f"{res['name']:<25} | {res['demand']:<10} | {res['sales_real']:<18} | {res['leftover']:<18} | {res['profit']:<15.2f} | {res['loss_vs_s0']:<15.2f}")
        print("-" * 115)
        print(f"Худший сценарий по прибыли: {worst_scenario['name']}")
        print(f"Величина потерь относительно S0: {worst_scenario['loss_vs_s0']:.2f} руб.")
        print("="*80 + "\n")

if __name__ == "__main__":
    # Ensure forecasts directory exists
    os.makedirs("forecasts", exist_ok=True)
    
    # Process all available sales files to save forecast tables as CSV
    print("Генерация таблиц прогнозов для всех SKU в csv...")
    for i in range(1, 13):
        csv_filename = f"sales_sku_{i:02d}.csv"
        if os.path.exists(csv_filename):
            # Print full details only for the user's primary variant (k=1)
            run_analysis(k=i, P=100.0, C=60.0, alpha=0.2, print_details=(i == 1))
    print("Все таблицы прогнозов успешно сохранены в папке 'forecasts' в формате CSV.")
