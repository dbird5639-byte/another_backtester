#!/usr/bin/env python3
"""
Alpha Decay Engine - Advanced signal decay and alpha persistence analysis
Built on top of base_engine.py
"""

import os
import sys
import pandas as pd
import numpy as np
import json
import time
import logging
import warnings
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FuturesTimeoutError
from backtesting import Backtest
import importlib.util
import inspect
from scipy import stats
from scipy.optimize import curve_fit

# Import base engine
try:
    from .base_engine import BaseEngine, BaseEngineConfig
except ImportError:
    from base_engine import BaseEngine, BaseEngineConfig

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore", message="A contingent SL/TP order would execute in the same bar*")
warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"backtesting\._stats")
warnings.filterwarnings("ignore", message="divide by zero encountered in scalar divide", category=RuntimeWarning)

@dataclass
class AlphaDecayEngineConfig(BaseEngineConfig):
    """Configuration for alpha decay engine"""
    # Alpha detection parameters
    min_alpha_threshold: float = 0.01
    window_size: int = 50
    significance_level: float = 0.05
    
    # Decay analysis parameters
    decay_window: int = 20
    min_signal_strength: float = 0.01
    decay_detection_method: str = "rolling"  # "rolling", "exponential", "linear"
    
    # Signal analysis
    enable_signal_analysis: bool = True
    enable_decay_analysis: bool = True
    enable_alpha_detection: bool = True
    enable_persistence_analysis: bool = True
    
    # Advanced decay metrics
    enable_half_life_analysis: bool = True
    enable_decay_cycles: bool = True
    enable_signal_autocorrelation: bool = True
    
    # Performance optimization
    parallel_workers: int = 2
    skip_existing_results: bool = True
    
    # Results directory handling
    results_subdir_prefix: str = "alpha_decay_backtest"
    
    # Output options
    save_json: bool = True
    save_csv: bool = True
    log_level: str = "INFO"

class AlphaDecayEngine(BaseEngine):
    """Alpha decay engine for signal decay and alpha persistence analysis"""
    
    def __init__(self, config: AlphaDecayEngineConfig = None):
        super().__init__(config or AlphaDecayEngineConfig(), "AlphaDecayEngine")
        self.config = self.config  # Type hint for IDE
    
    def calculate_alpha_periods(self, data: pd.DataFrame) -> Dict:
        """Detect periods where strategy generates significant alpha"""
        try:
            # Calculate returns
            returns = data['Close'].pct_change().dropna()
            
            # Calculate rolling alpha (excess return)
            rolling_alpha = returns.rolling(window=self.config.window_size, min_periods=1).mean()
            
            # Calculate rolling significance
            rolling_std = returns.rolling(window=self.config.window_size, min_periods=1).std()
            denom = (rolling_std / np.sqrt(self.config.window_size)).replace(0, np.nan)
            rolling_t_stat = rolling_alpha / denom
            
            # Calculate p-value for two-tailed test
            rolling_p_value = 2 * (1 - stats.norm.cdf(np.abs(rolling_t_stat)))
            
            # Identify significant alpha periods
            significant_periods = rolling_p_value < self.config.significance_level
            alpha_periods = significant_periods & (rolling_alpha > self.config.min_alpha_threshold)
            
            return {
                'alpha_periods': alpha_periods.sum(),
                'alpha_frequency': alpha_periods.sum() / len(alpha_periods),
                'alpha_strength': rolling_alpha[alpha_periods].mean() if alpha_periods.any() else 0,
                'alpha_volatility': rolling_alpha[alpha_periods].std() if alpha_periods.any() else 0,
                'rolling_alpha': rolling_alpha.tolist(),
                'rolling_p_value': rolling_p_value.tolist()
            }
            
        except Exception as e:
            self.logger.error(f"Error calculating alpha periods: {e}")
            return {'alpha_periods': 0, 'alpha_frequency': 0, 'alpha_strength': 0}
    
    def analyze_signal_decay(self, data: pd.DataFrame) -> Dict:
        """Analyze how signals decay over time"""
        try:
            if not self.config.enable_decay_analysis:
                return {'decay_analysis_performed': False}
            
            # Calculate returns
            returns = data['Close'].pct_change().dropna()
            
            if len(returns) < self.config.decay_window:
                return {'decay_analysis_performed': False, 'error': 'Insufficient data for decay analysis'}
            
            if self.config.decay_detection_method == "rolling":
                return self.rolling_decay_analysis(returns)
            elif self.config.decay_detection_method == "exponential":
                return self.exponential_decay_analysis(returns)
            else:
                return self.linear_decay_analysis(returns)
                
        except Exception as e:
            self.logger.error(f"Error in signal decay analysis: {e}")
            return {'decay_analysis_performed': False, 'error': str(e)}
    
    def rolling_decay_analysis(self, returns: pd.Series) -> Dict:
        """Rolling window decay analysis"""
        try:
            decay_windows = []
            
            for i in range(self.config.decay_window, len(returns)):
                window_returns = returns.iloc[i-self.config.decay_window:i]
                window_mean = window_returns.mean()
                window_std = window_returns.std()
                
                if window_std > 0:
                    decay_windows.append({
                        'window_end': i,
                        'mean_return': window_mean,
                        'volatility': window_std,
                        'sharpe': window_mean / window_std
                    })
            
            if not decay_windows:
                return {'decay_analysis_performed': False, 'error': 'No valid decay windows'}
            
            # Calculate decay metrics
            mean_returns = [w['mean_return'] for w in decay_windows]
            volatilities = [w['volatility'] for w in decay_windows]
            sharpes = [w['sharpe'] for w in decay_windows]
            
            return {
                'decay_analysis_performed': True,
                'method': 'rolling',
                'n_windows': len(decay_windows),
                'mean_return_trend': self.calculate_trend(mean_returns),
                'volatility_trend': self.calculate_trend(volatilities),
                'sharpe_trend': self.calculate_trend(sharpes),
                'decay_windows': decay_windows
            }
            
        except Exception as e:
            self.logger.error(f"Error in rolling decay analysis: {e}")
            return {'decay_analysis_performed': False, 'error': str(e)}
    
    def exponential_decay_analysis(self, returns: pd.Series) -> Dict:
        """Exponential decay analysis"""
        try:
            # Calculate rolling metrics
            rolling_returns = returns.rolling(window=self.config.decay_window).mean()
            rolling_returns = rolling_returns.dropna()
            
            if len(rolling_returns) < 10:
                return {'decay_analysis_performed': False, 'error': 'Insufficient data for exponential decay analysis'}
            
            # Fit exponential decay model: y = a * exp(-b * x)
            x = np.arange(len(rolling_returns))
            y = np.abs(rolling_returns.values)
            
            try:
                # Remove zeros and negative values
                mask = y > 0
                x_fit = x[mask]
                y_fit = y[mask]
                
                if len(y_fit) < 5:
                    return {'decay_analysis_performed': False, 'error': 'Insufficient positive values for exponential fit'}
                
                # Fit exponential decay
                popt, pcov = curve_fit(self.exponential_decay_func, x_fit, y_fit, maxfev=1000)
                a, b = popt
                
                # Calculate half-life
                half_life = np.log(2) / b if b > 0 else np.inf
                
                return {
                    'decay_analysis_performed': True,
                    'method': 'exponential',
                    'decay_rate': b,
                    'initial_amplitude': a,
                    'half_life': half_life,
                    'r_squared': self.calculate_r_squared(y_fit, self.exponential_decay_func(x_fit, *popt))
                }
                
            except Exception as e:
                self.logger.error(f"Error fitting exponential decay: {e}")
                return {'decay_analysis_performed': False, 'error': f'Exponential fit failed: {e}'}
                
        except Exception as e:
            self.logger.error(f"Error in exponential decay analysis: {e}")
            return {'decay_analysis_performed': False, 'error': str(e)}
    
    def linear_decay_analysis(self, returns: pd.Series) -> Dict:
        """Linear decay analysis"""
        try:
            # Calculate rolling metrics
            rolling_returns = returns.rolling(window=self.config.decay_window).mean()
            rolling_returns = rolling_returns.dropna()
            
            if len(rolling_returns) < 5:
                return {'decay_analysis_performed': False, 'error': 'Insufficient data for linear decay analysis'}
            
            # Fit linear decay model: y = a + b * x
            x = np.arange(len(rolling_returns))
            y = rolling_returns.values
            
            slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
            
            return {
                'decay_analysis_performed': True,
                'method': 'linear',
                'slope': slope,
                'intercept': intercept,
                'r_squared': r_value ** 2,
                'p_value': p_value,
                'std_error': std_err
            }
            
        except Exception as e:
            self.logger.error(f"Error in linear decay analysis: {e}")
            return {'decay_analysis_performed': False, 'error': str(e)}
    
    def exponential_decay_func(self, x, a, b):
        """Exponential decay function for curve fitting"""
        return a * np.exp(-b * x)
    
    def calculate_signal_half_life(self, data: pd.DataFrame) -> float:
        """Calculate half-life of signal decay"""
        try:
            if not self.config.enable_half_life_analysis:
                return 0
            
            # Calculate returns
            returns = data['Close'].pct_change().dropna()
            
            if len(returns) < 20:
                return 0
            
            # Calculate rolling Sharpe ratio as signal strength
            rolling_sharpe = returns.rolling(window=20).mean() / returns.rolling(window=20).std()
            rolling_sharpe = rolling_sharpe.dropna()
            
            if len(rolling_sharpe) < 10:
                return 0
            
            # Fit exponential decay to signal strength
            x = np.arange(len(rolling_sharpe))
            y = np.abs(rolling_sharpe.values)
            
            # Remove zeros and negative values
            mask = y > 0
            x_fit = x[mask]
            y_fit = y[mask]
            
            if len(y_fit) < 5:
                return 0
            
            try:
                popt, _ = curve_fit(self.exponential_decay_func, x_fit, y_fit, maxfev=1000)
                a, b = popt
                half_life = np.log(2) / b if b > 0 else np.inf
                return min(half_life, len(returns))  # Cap at data length
            except:
                return 0
                
        except Exception as e:
            self.logger.error(f"Error calculating signal half-life: {e}")
            return 0
    
    def analyze_signal_autocorrelation(self, data: pd.DataFrame) -> Dict:
        """Analyze signal autocorrelation"""
        try:
            if not self.config.enable_signal_autocorrelation:
                return {'autocorrelation_analysis_performed': False}
            
            # Calculate returns
            returns = data['Close'].pct_change().dropna()
            
            if len(returns) < 50:
                return {'autocorrelation_analysis_performed': False, 'error': 'Insufficient data for autocorrelation analysis'}
            
            # Calculate autocorrelation for different lags
            max_lags = min(20, len(returns) // 4)
            autocorrelations = []
            
            for lag in range(1, max_lags + 1):
                if len(returns) > lag:
                    corr = returns.autocorr(lag=lag)
                    if not np.isnan(corr):
                        autocorrelations.append({'lag': lag, 'correlation': corr})
            
            if not autocorrelations:
                return {'autocorrelation_analysis_performed': False, 'error': 'No valid autocorrelations'}
            
            # Calculate persistence metrics
            correlations = [ac['correlation'] for ac in autocorrelations]
            max_autocorr = max(correlations) if correlations else 0
            avg_autocorr = np.mean(correlations) if correlations else 0
            
            # Calculate decay rate of autocorrelation
            if len(correlations) > 1:
                decay_rate = self.calculate_trend(correlations)
            else:
                decay_rate = 0
            
            return {
                'autocorrelation_analysis_performed': True,
                'max_autocorrelation': max_autocorr,
                'avg_autocorrelation': avg_autocorr,
                'decay_rate': decay_rate,
                'autocorrelations': autocorrelations
            }
            
        except Exception as e:
            self.logger.error(f"Error in signal autocorrelation analysis: {e}")
            return {'autocorrelation_analysis_performed': False, 'error': str(e)}
    
    def detect_decay_cycles(self, data: pd.DataFrame) -> Dict:
        """Detect recurring decay cycles"""
        try:
            if not self.config.enable_decay_cycles:
                return {'decay_cycles_performed': False}
            
            # Calculate returns
            returns = data['Close'].pct_change().dropna()
            
            if len(returns) < 100:
                return {'decay_cycles_performed': False, 'error': 'Insufficient data for cycle detection'}
            
            # Calculate rolling volatility as a proxy for signal strength
            rolling_vol = returns.rolling(window=20).std()
            rolling_vol = rolling_vol.dropna()
            
            # Find peaks and troughs in volatility
            from scipy.signal import find_peaks
            
            peaks, _ = find_peaks(rolling_vol, height=rolling_vol.quantile(0.7))
            troughs, _ = find_peaks(-rolling_vol, height=-rolling_vol.quantile(0.3))
            
            # Calculate cycle statistics
            if len(peaks) > 1:
                peak_intervals = np.diff(peaks)
                avg_cycle_length = np.mean(peak_intervals)
                cycle_std = np.std(peak_intervals)
            else:
                avg_cycle_length = 0
                cycle_std = 0
            
            return {
                'decay_cycles_performed': True,
                'n_peaks': len(peaks),
                'n_troughs': len(troughs),
                'avg_cycle_length': avg_cycle_length,
                'cycle_std': cycle_std,
                'cycle_consistency': 1 - (cycle_std / max(avg_cycle_length, 1)) if avg_cycle_length > 0 else 0
            }
            
        except Exception as e:
            self.logger.error(f"Error detecting decay cycles: {e}")
            return {'decay_cycles_performed': False, 'error': str(e)}
    
    def calculate_trend(self, values: List[float]) -> float:
        """Calculate trend in values"""
        try:
            if len(values) < 2:
                return 0
            
            x = np.arange(len(values))
            slope, _ = np.polyfit(x, values, 1)
            return slope
            
        except:
            return 0
    
    def calculate_r_squared(self, y_actual, y_predicted) -> float:
        """Calculate R-squared"""
        try:
            ss_res = np.sum((y_actual - y_predicted) ** 2)
            ss_tot = np.sum((y_actual - np.mean(y_actual)) ** 2)
            return 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
        except:
            return 0
    
    def run_single_backtest(self, data_file: str, strategy_file: str) -> Dict:
        """Run single backtest with alpha decay analysis"""
        try:
            # Load data and strategy
            data = self.load_data(data_file)
            strategy_class = self.load_strategy(strategy_file)
            
            # Run backtest
            bt_result = self.run_backtest(data, strategy_class)
            if bt_result is None:
                return None
            
            # Run alpha decay analysis
            alpha_result = self.calculate_alpha_periods(data)
            decay_result = self.analyze_signal_decay(data)
            half_life = self.calculate_signal_half_life(data)
            autocorr_result = self.analyze_signal_autocorrelation(data)
            cycle_result = self.detect_decay_cycles(data)
            
            # Combine all results
            result = {
                'data_file': data_file,
                'strategy_file': strategy_file,
                'timestamp': datetime.now().isoformat(),
                'alpha_analysis': alpha_result,
                'decay_analysis': decay_result,
                'signal_half_life': half_life,
                'autocorrelation_analysis': autocorr_result,
                'decay_cycles': cycle_result,
                **bt_result
            }
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error in single backtest {data_file}/{strategy_file}: {e}")
            return None
    
    def run(self):
        """Main run method"""
        try:
            self.start_time = time.time()
            self.logger.info(f"Starting {self.engine_name}")
            
            # Get all data and strategy files
            data_files = [f for f in os.listdir(self.config.data_path) if f.endswith('.csv')]
            strategy_files = [f for f in os.listdir(self.config.strategies_path) if f.endswith('.py')]
            
            if not data_files:
                self.logger.error("No data files found")
                return
            
            if not strategy_files:
                self.logger.error("No strategy files found")
                return
            
            self.logger.info(f"Found {len(data_files)} data files and {len(strategy_files)} strategy files")
            
            # Create all combinations
            combinations = []
            for data_file in data_files:
                for strategy_file in strategy_files:
                    combinations.append((data_file, strategy_file))
            
            self.total_combinations = len(combinations)
            self.logger.info(f"Total combinations: {self.total_combinations}")
            
            # Run backtests
            if self.config.parallel_workers > 1:
                self.run_parallel_backtests(combinations)
            else:
                self.run_sequential_backtests(combinations)
            
            # Save results
            if self.results:
                results_dir = self.save_results(self.results, self.engine_name)
                self.display_summary(self.results)
            
            # Performance stats
            if self.config.show_performance_stats:
                elapsed_time = time.time() - self.start_time
                self.logger.info(f"Total time: {elapsed_time:.2f} seconds")
                self.logger.info(f"Combinations per second: {self.total_combinations / elapsed_time:.2f}")
            
        except Exception as e:
            self.logger.error(f"Error in {self.engine_name}: {e}")
            raise
    
    def run_parallel_backtests(self, combinations: List[Tuple[str, str]]):
        """Run backtests in parallel"""
        with ThreadPoolExecutor(max_workers=self.config.parallel_workers) as executor:
            # Submit all tasks
            future_to_combo = {
                executor.submit(self.run_single_backtest, data_file, strategy_file): (data_file, strategy_file)
                for data_file, strategy_file in combinations
            }
            
            # Process completed tasks
            for future in as_completed(future_to_combo):
                data_file, strategy_file = future_to_combo[future]
                try:
                    result = future.result(timeout=self.config.backtest_timeout)
                    self.results.append(result)
                    self.processed_count += 1
                    
                    if self.config.verbose and self.processed_count % self.config.progress_interval == 0:
                        self.logger.info(f"Processed {self.processed_count}/{self.total_combinations} combinations")
                        
                except TimeoutError:
                    self.logger.warning(f"Timeout for {data_file}/{strategy_file}")
                    self.results.append(None)
                except Exception as e:
                    self.logger.error(f"Error processing {data_file}/{strategy_file}: {e}")
                    self.results.append(None)
    
    def run_sequential_backtests(self, combinations: List[Tuple[str, str]]):
        """Run backtests sequentially"""
        for i, (data_file, strategy_file) in enumerate(combinations):
            try:
                result = self.run_single_backtest(data_file, strategy_file)
                self.results.append(result)
                self.processed_count += 1
                
                if self.config.verbose and self.processed_count % self.config.progress_interval == 0:
                    self.logger.info(f"Processed {self.processed_count}/{self.total_combinations} combinations")
                    
            except Exception as e:
                self.logger.error(f"Error processing {data_file}/{strategy_file}: {e}")
                self.results.append(None)

# Example usage
if __name__ == "__main__":
    # Create configuration
    config = AlphaDecayEngineConfig()
    config.enable_decay_analysis = True
    config.decay_window = 30
    config.parallel_workers = 2
    config.verbose = True
    
    # Create and run engine
    engine = AlphaDecayEngine(config)
    engine.run()
