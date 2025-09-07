#!/usr/bin/env python3
"""
Validation Engine - Comprehensive validation with multiple testing methodologies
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
from sklearn.model_selection import TimeSeriesSplit
from sklearn.utils import resample
from scipy import stats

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
class ValidationEngineConfig(BaseEngineConfig):
    """Configuration for validation engine"""
    # Validation parameters
    n_splits: int = 5
    test_size: float = 0.2
    validation_size: float = 0.2
    n_bootstrap_samples: int = 100
    n_permutations: int = 50
    confidence_level: float = 0.95
    significance_level: float = 0.05
    
    # Walk-forward parameters
    walkforward_train_size: int = 700
    walkforward_test_size: int = 300
    walkforward_step_size: int = 300
    
    # Performance optimization
    parallel_workers: int = 2
    skip_existing_results: bool = True
    
    # Results directory handling
    results_subdir_prefix: str = "validation_backtest"
    
    # Output options
    save_json: bool = True
    save_csv: bool = True
    log_level: str = "INFO"

class ValidationEngine(BaseEngine):
    """Validation engine with comprehensive testing methods"""
    
    def __init__(self, config: ValidationEngineConfig = None):
        super().__init__(config or ValidationEngineConfig(), "ValidationEngine")
        self.config = self.config  # Type hint for IDE
    
    def run_cross_validation(self, data: pd.DataFrame, strategy_class) -> Dict:
        """Run time series cross-validation"""
        try:
            tscv = TimeSeriesSplit(n_splits=self.config.n_splits)
            cv_results = []
            
            for fold, (train_idx, test_idx) in enumerate(tscv.split(data)):
                train_data = data.iloc[train_idx]
                test_data = data.iloc[test_idx]
                
                # Run backtest on training data
                train_result = self.run_backtest(train_data, strategy_class)
                if train_result is None:
                    continue
                
                # Run backtest on test data
                test_result = self.run_backtest(test_data, strategy_class)
                if test_result is None:
                    continue
                
                cv_results.append({
                    'fold': fold,
                    'train_size': len(train_data),
                    'test_size': len(test_data),
                    'train_return': train_result.get('Return [%]', 0),
                    'test_return': test_result.get('Return [%]', 0),
                    'train_sharpe': train_result.get('Sharpe Ratio', 0),
                    'test_sharpe': test_result.get('Sharpe Ratio', 0),
                    'train_drawdown': train_result.get('Max. Drawdown [%]', 0),
                    'test_drawdown': test_result.get('Max. Drawdown [%]', 0),
                    'train_win_rate': train_result.get('Win Rate [%]', 0),
                    'test_win_rate': test_result.get('Win Rate [%]', 0)
                })
            
            if not cv_results:
                return {'cross_validation_performed': False, 'error': 'No valid CV results'}
            
            # Calculate cross-validation statistics
            train_returns = [r['train_return'] for r in cv_results]
            test_returns = [r['test_return'] for r in cv_results]
            train_sharpes = [r['train_sharpe'] for r in cv_results]
            test_sharpes = [r['test_sharpe'] for r in cv_results]
            
            return {
                'cross_validation_performed': True,
                'n_folds': len(cv_results),
                'train_return': {
                    'mean': np.mean(train_returns),
                    'std': np.std(train_returns),
                    'min': np.min(train_returns),
                    'max': np.max(train_returns)
                },
                'test_return': {
                    'mean': np.mean(test_returns),
                    'std': np.std(test_returns),
                    'min': np.min(test_returns),
                    'max': np.max(test_returns)
                },
                'train_sharpe': {
                    'mean': np.mean(train_sharpes),
                    'std': np.std(train_sharpes),
                    'min': np.min(train_sharpes),
                    'max': np.max(train_sharpes)
                },
                'test_sharpe': {
                    'mean': np.mean(test_sharpes),
                    'std': np.std(test_sharpes),
                    'min': np.min(test_sharpes),
                    'max': np.max(test_sharpes)
                },
                'performance_degradation': np.mean(train_returns) - np.mean(test_returns),
                'sharpe_degradation': np.mean(train_sharpes) - np.mean(test_sharpes),
                'overfitting_score': self.calculate_overfitting_score(train_returns, test_returns),
                'stability_score': self.calculate_stability_score(test_returns)
            }
            
        except Exception as e:
            self.logger.error(f"Error in cross-validation: {e}")
            return {'cross_validation_performed': False, 'error': str(e)}
    
    def run_walkforward_analysis(self, data: pd.DataFrame, strategy_class) -> Dict:
        """Run walk-forward analysis"""
        try:
            total_size = len(data)
            train_size = self.config.walkforward_train_size
            test_size = self.config.walkforward_test_size
            step_size = self.config.walkforward_step_size
            
            if total_size < train_size + test_size:
                return {'walkforward_performed': False, 'error': 'Data too short for walk-forward analysis'}
            
            walkforward_results = []
            
            for start_idx in range(0, total_size - train_size - test_size + 1, step_size):
                train_end = start_idx + train_size
                test_start = train_end
                test_end = min(test_start + test_size, total_size)
                
                if test_end - test_start < test_size // 2:
                    break
                
                train_data = data.iloc[start_idx:train_end]
                test_data = data.iloc[test_start:test_end]
                
                # Run backtest on training data
                train_result = self.run_backtest(train_data, strategy_class)
                if train_result is None:
                    continue
                
                # Run backtest on test data
                test_result = self.run_backtest(test_data, strategy_class)
                if test_result is None:
                    continue
                
                walkforward_results.append({
                    'window': len(walkforward_results),
                    'train_start': start_idx,
                    'train_end': train_end,
                    'test_start': test_start,
                    'test_end': test_end,
                    'train_return': train_result.get('Return [%]', 0),
                    'test_return': test_result.get('Return [%]', 0),
                    'train_sharpe': train_result.get('Sharpe Ratio', 0),
                    'test_sharpe': test_result.get('Sharpe Ratio', 0),
                    'train_drawdown': train_result.get('Max. Drawdown [%]', 0),
                    'test_drawdown': test_result.get('Max. Drawdown [%]', 0)
                })
            
            if not walkforward_results:
                return {'walkforward_performed': False, 'error': 'No valid walk-forward windows'}
            
            # Calculate walk-forward statistics
            train_returns = [r['train_return'] for r in walkforward_results]
            test_returns = [r['test_return'] for r in walkforward_results]
            train_sharpes = [r['train_sharpe'] for r in walkforward_results]
            test_sharpes = [r['test_sharpe'] for r in walkforward_results]
            
            return {
                'walkforward_performed': True,
                'n_windows': len(walkforward_results),
                'train_return': {
                    'mean': np.mean(train_returns),
                    'std': np.std(train_returns),
                    'trend': self.calculate_trend(train_returns)
                },
                'test_return': {
                    'mean': np.mean(test_returns),
                    'std': np.std(test_returns),
                    'trend': self.calculate_trend(test_returns)
                },
                'train_sharpe': {
                    'mean': np.mean(train_sharpes),
                    'std': np.std(train_sharpes),
                    'trend': self.calculate_trend(train_sharpes)
                },
                'test_sharpe': {
                    'mean': np.mean(test_sharpes),
                    'std': np.std(test_sharpes),
                    'trend': self.calculate_trend(test_sharpes)
                },
                'performance_degradation': np.mean(train_returns) - np.mean(test_returns),
                'sharpe_degradation': np.mean(train_sharpes) - np.mean(test_sharpes),
                'overfitting_score': self.calculate_overfitting_score(train_returns, test_returns),
                'stability_score': self.calculate_stability_score(test_returns)
            }
            
        except Exception as e:
            self.logger.error(f"Error in walk-forward analysis: {e}")
            return {'walkforward_performed': False, 'error': str(e)}
    
    def run_bootstrap_validation(self, data: pd.DataFrame, strategy_class, n_samples: int = 100) -> Dict:
        """Run bootstrap validation"""
        try:
            bootstrap_results = []
            
            for _ in range(n_samples):
                # Bootstrap sample
                sample_data = resample(data, n_samples=len(data), replace=True)
                sample_data = sample_data.sort_index()  # Maintain time order
                
                # Run backtest on bootstrap sample
                result = self.run_backtest(sample_data, strategy_class)
                if result:
                    bootstrap_results.append({
                        'return': result.get('Return [%]', 0),
                        'sharpe': result.get('Sharpe Ratio', 0),
                        'drawdown': result.get('Max. Drawdown [%]', 0),
                        'win_rate': result.get('Win Rate [%]', 0)
                    })
            
            if not bootstrap_results:
                return {'bootstrap_performed': False, 'error': 'No valid bootstrap results'}
            
            # Calculate bootstrap statistics
            returns = [r['return'] for r in bootstrap_results]
            sharpes = [r['sharpe'] for r in bootstrap_results]
            drawdowns = [r['drawdown'] for r in bootstrap_results]
            win_rates = [r['win_rate'] for r in bootstrap_results]
            
            alpha = 1 - self.config.confidence_level
            lower_percentile = (alpha / 2) * 100
            upper_percentile = (1 - alpha / 2) * 100
            
            return {
                'bootstrap_performed': True,
                'n_samples': len(bootstrap_results),
                'return': {
                    'mean': np.mean(returns),
                    'std': np.std(returns),
                    'ci_lower': np.percentile(returns, lower_percentile),
                    'ci_upper': np.percentile(returns, upper_percentile)
                },
                'sharpe': {
                    'mean': np.mean(sharpes),
                    'std': np.std(sharpes),
                    'ci_lower': np.percentile(sharpes, lower_percentile),
                    'ci_upper': np.percentile(sharpes, upper_percentile)
                },
                'drawdown': {
                    'mean': np.mean(drawdowns),
                    'std': np.std(drawdowns),
                    'ci_lower': np.percentile(drawdowns, lower_percentile),
                    'ci_upper': np.percentile(drawdowns, upper_percentile)
                },
                'win_rate': {
                    'mean': np.mean(win_rates),
                    'std': np.std(win_rates),
                    'ci_lower': np.percentile(win_rates, lower_percentile),
                    'ci_upper': np.percentile(win_rates, upper_percentile)
                }
            }
            
        except Exception as e:
            self.logger.error(f"Error in bootstrap validation: {e}")
            return {'bootstrap_performed': False, 'error': str(e)}
    
    def run_permutation_test(self, data: pd.DataFrame, strategy_class, n_permutations: int = 50) -> Dict:
        """Run permutation test for significance"""
        try:
            # Run original backtest
            original_result = self.run_backtest(data, strategy_class)
            if original_result is None:
                return {'significant': False, 'p_value': 1.0, 'original_sharpe': 0}
            
            original_sharpe = original_result.get('Sharpe Ratio', 0)
            original_return = original_result.get('Return [%]', 0)
            
            # Run permutation tests
            permuted_sharpes = []
            permuted_returns = []
            
            for _ in range(n_permutations):
                # Shuffle the data
                shuffled_data = data.copy()
                shuffled_data['Close'] = shuffled_data['Close'].sample(frac=1).values
                shuffled_data['Open'] = shuffled_data['Open'].sample(frac=1).values
                shuffled_data['High'] = shuffled_data['High'].sample(frac=1).values
                shuffled_data['Low'] = shuffled_data['Low'].sample(frac=1).values
                
                # Run backtest on shuffled data
                permuted_result = self.run_backtest(shuffled_data, strategy_class)
                if permuted_result:
                    permuted_sharpes.append(permuted_result.get('Sharpe Ratio', 0))
                    permuted_returns.append(permuted_result.get('Return [%]', 0))
            
            if not permuted_sharpes:
                return {'significant': False, 'p_value': 1.0, 'original_sharpe': original_sharpe}
            
            # Calculate p-values
            sharpe_p_value = np.mean(np.array(permuted_sharpes) >= original_sharpe)
            return_p_value = np.mean(np.array(permuted_returns) >= original_return)
            
            # Overall significance
            significant = sharpe_p_value < self.config.significance_level and return_p_value < self.config.significance_level
            
            return {
                'significant': significant,
                'sharpe_p_value': sharpe_p_value,
                'return_p_value': return_p_value,
                'original_sharpe': original_sharpe,
                'original_return': original_return,
                'permuted_sharpes': permuted_sharpes,
                'permuted_returns': permuted_returns
            }
            
        except Exception as e:
            self.logger.error(f"Error in permutation test: {e}")
            return {'significant': False, 'p_value': 1.0, 'original_sharpe': 0}
    
    def calculate_overfitting_score(self, train_returns: List[float], test_returns: List[float]) -> float:
        """Calculate overfitting score"""
        try:
            if not train_returns or not test_returns:
                return 0
            
            train_mean = np.mean(train_returns)
            test_mean = np.mean(test_returns)
            
            if abs(train_mean) < 0.001:
                return 0
            
            return (train_mean - test_mean) / abs(train_mean)
            
        except:
            return 0
    
    def calculate_stability_score(self, returns: List[float]) -> float:
        """Calculate stability score"""
        try:
            if not returns or len(returns) < 2:
                return 0
            
            mean_return = np.mean(returns)
            std_return = np.std(returns)
            
            if abs(mean_return) < 0.001:
                return 0
            
            return 1 - (std_return / abs(mean_return))
            
        except:
            return 0
    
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
    
    def run_single_backtest(self, data_file: str, strategy_file: str) -> Dict:
        """Run single backtest with comprehensive validation"""
        try:
            # Load data and strategy
            data = self.load_data(data_file)
            strategy_class = self.load_strategy(strategy_file)
            
            # Run backtest
            bt_result = self.run_backtest(data, strategy_class)
            if bt_result is None:
                return None
            
            # Run validation tests
            cv_result = self.run_cross_validation(data, strategy_class)
            walkforward_result = self.run_walkforward_analysis(data, strategy_class)
            bootstrap_result = self.run_bootstrap_validation(data, strategy_class, self.config.n_bootstrap_samples)
            permutation_result = self.run_permutation_test(data, strategy_class, self.config.n_permutations)
            
            # Combine all results
            result = {
                'data_file': data_file,
                'strategy_file': strategy_file,
                'timestamp': datetime.now().isoformat(),
                'cross_validation': cv_result,
                'walkforward_analysis': walkforward_result,
                'bootstrap_validation': bootstrap_result,
                'permutation_test': permutation_result,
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
    config = ValidationEngineConfig()
    config.n_splits = 10
    config.n_permutations = 100
    config.n_bootstrap_samples = 50
    config.parallel_workers = 2
    config.verbose = True
    
    # Create and run engine
    engine = ValidationEngine(config)
    engine.run()
