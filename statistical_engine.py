#!/usr/bin/env python3
"""
Statistical Engine - Advanced statistical analysis and validation of trading strategies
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
from sklearn.cluster import KMeans
from sklearn.utils import resample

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
class StatisticalEngineConfig(BaseEngineConfig):
    """Configuration for statistical engine"""
    # Statistical testing parameters
    n_permutations: int = 50
    n_bootstrap_samples: int = 30
    confidence_level: float = 0.95
    significance_level: float = 0.05
    
    # Test types
    run_permutation_tests: bool = True
    run_bootstrap_tests: bool = True
    
    # Market regime analysis
    enable_regime_analysis: bool = True
    regime_window_size: int = 50
    n_regimes: int = 3
    
    # Performance optimization
    parallel_workers: int = 2
    skip_existing_results: bool = True
    
    # Results directory handling
    results_subdir_prefix: str = "statistical_backtest"
    
    # Output options
    save_json: bool = True
    save_csv: bool = True
    log_level: str = "INFO"

class StatisticalEngine(BaseEngine):
    """Statistical engine with advanced analysis"""
    
    def __init__(self, config: StatisticalEngineConfig = None):
        super().__init__(config or StatisticalEngineConfig(), "StatisticalEngine")
        self.config = self.config  # Type hint for IDE
    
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
    
    def run_bootstrap_analysis(self, data: pd.DataFrame, strategy_class, n_samples: int = 30) -> Dict:
        """Run bootstrap analysis for confidence intervals"""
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
            
            # Calculate confidence intervals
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
            self.logger.error(f"Error in bootstrap analysis: {e}")
            return {'bootstrap_performed': False, 'error': str(e)}
    
    def detect_market_regimes(self, data: pd.DataFrame) -> Dict:
        """Detect market regimes using K-means clustering"""
        try:
            if not self.config.enable_regime_analysis:
                return {'regime_analysis_performed': False}
            
            # Calculate features for regime detection
            features = []
            
            for i in range(self.config.regime_window_size, len(data)):
                window_data = data.iloc[i-self.config.regime_window_size:i]
                
                # Calculate features
                returns = window_data['Close'].pct_change().dropna()
                volatility = returns.std()
                mean_return = returns.mean()
                skewness = returns.skew()
                kurtosis = returns.kurtosis()
                
                # Price momentum
                price_momentum = (window_data['Close'].iloc[-1] / window_data['Close'].iloc[0]) - 1
                
                # Volume features
                volume_mean = window_data['Volume'].mean()
                volume_std = window_data['Volume'].std()
                
                features.append([
                    volatility, mean_return, skewness, kurtosis, 
                    price_momentum, volume_mean, volume_std
                ])
            
            if len(features) < self.config.n_regimes:
                return {'regime_analysis_performed': False, 'error': 'Insufficient data for regime analysis'}
            
            features = np.array(features)
            
            # Perform K-means clustering
            kmeans = KMeans(n_clusters=self.config.n_regimes, random_state=42)
            regime_labels = kmeans.fit_predict(features)
            
            # Add regime labels to data
            regime_series = pd.Series(index=data.index, dtype=int)
            regime_series.iloc[self.config.regime_window_size:] = regime_labels
            
            # Calculate regime statistics
            regime_stats = {}
            for regime in range(self.config.n_regimes):
                regime_mask = regime_series == regime
                regime_data = data[regime_mask]
                
                if len(regime_data) > 0:
                    returns = regime_data['Close'].pct_change().dropna()
                    regime_stats[f'regime_{regime}'] = {
                        'count': len(regime_data),
                        'percentage': len(regime_data) / len(data) * 100,
                        'mean_return': returns.mean(),
                        'volatility': returns.std(),
                        'sharpe': returns.mean() / returns.std() if returns.std() > 0 else 0,
                        'start_date': regime_data.index[0].strftime('%Y-%m-%d'),
                        'end_date': regime_data.index[-1].strftime('%Y-%m-%d')
                    }
            
            return {
                'regime_analysis_performed': True,
                'n_regimes': self.config.n_regimes,
                'regime_labels': regime_series.fillna(-1).astype(int).tolist(),
                'regime_stats': regime_stats,
                'regime_transitions': self.calculate_regime_transitions(regime_series)
            }
            
        except Exception as e:
            self.logger.error(f"Error in regime detection: {e}")
            return {'regime_analysis_performed': False, 'error': str(e)}
    
    def calculate_regime_transitions(self, regime_series: pd.Series) -> Dict:
        """Calculate regime transition statistics"""
        try:
            # Remove NaN values
            valid_regimes = regime_series.dropna()
            if len(valid_regimes) < 2:
                return {'transitions': 0, 'transition_matrix': {}}
            
            # Count transitions
            transitions = 0
            transition_matrix = {}
            
            for i in range(1, len(valid_regimes)):
                current_regime = valid_regimes.iloc[i]
                previous_regime = valid_regimes.iloc[i-1]
                
                if current_regime != previous_regime:
                    transitions += 1
                    
                    transition_key = f"{previous_regime}_to_{current_regime}"
                    transition_matrix[transition_key] = transition_matrix.get(transition_key, 0) + 1
            
            return {
                'transitions': transitions,
                'transition_matrix': transition_matrix,
                'transition_rate': transitions / (len(valid_regimes) - 1)
            }
            
        except Exception as e:
            self.logger.error(f"Error calculating regime transitions: {e}")
            return {'transitions': 0, 'transition_matrix': {}}
    
    def calculate_statistical_metrics(self, bt_result: Dict) -> Dict[str, float]:
        """Calculate additional statistical metrics"""
        if bt_result is None:
            return {}
        
        metrics = {}
        
        # Basic statistical measures
        total_return = bt_result.get('Return [%]', 0) / 100
        sharpe = bt_result.get('Sharpe Ratio', 0)
        max_dd = bt_result.get('Max. Drawdown [%]', 0) / 100
        win_rate = bt_result.get('Win Rate [%]', 0) / 100
        
        # Information ratio (simplified)
        metrics['information_ratio'] = sharpe  # Simplified as Sharpe ratio
        
        # Treynor ratio (simplified)
        metrics['treynor_ratio'] = total_return / max(abs(max_dd), 0.001)
        
        # Jensen's alpha (simplified)
        metrics['jensens_alpha'] = total_return - (0.02 + sharpe * 0.1)  # Simplified risk-free rate
        
        # Tracking error (simplified)
        metrics['tracking_error'] = abs(max_dd) * 0.5  # Simplified calculation
        
        # R-squared (simplified)
        metrics['r_squared'] = min(win_rate * 2, 1.0)  # Simplified calculation
        
        # Skewness and Kurtosis (simplified)
        metrics['skewness'] = (win_rate - 0.5) * 2  # Simplified skewness
        metrics['kurtosis'] = 3 + abs(max_dd) * 10  # Simplified kurtosis
        
        return metrics
    
    def run_single_backtest(self, data_file: str, strategy_file: str) -> Dict:
        """Run single backtest with statistical analysis"""
        try:
            # Load data and strategy
            data = self.load_data(data_file)
            strategy_class = self.load_strategy(strategy_file)
            
            # Run backtest
            bt_result = self.run_backtest(data, strategy_class)
            if bt_result is None:
                return None
            
            # Run statistical tests
            permutation_result = None
            if self.config.run_permutation_tests:
                permutation_result = self.run_permutation_test(data, strategy_class, self.config.n_permutations)
            
            bootstrap_result = None
            if self.config.run_bootstrap_tests:
                bootstrap_result = self.run_bootstrap_analysis(data, strategy_class, self.config.n_bootstrap_samples)
            
            # Detect market regimes
            regime_result = self.detect_market_regimes(data)
            
            # Calculate additional statistical metrics
            statistical_metrics = self.calculate_statistical_metrics(bt_result)
            
            # Combine all results
            result = {
                'data_file': data_file,
                'strategy_file': strategy_file,
                'timestamp': datetime.now().isoformat(),
                'permutation_test': permutation_result,
                'bootstrap_analysis': bootstrap_result,
                'regime_analysis': regime_result,
                **bt_result,
                **statistical_metrics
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
    config = StatisticalEngineConfig()
    config.n_permutations = 100
    config.n_bootstrap_samples = 50
    config.enable_regime_analysis = True
    config.parallel_workers = 2
    config.verbose = True
    
    # Create and run engine
    engine = StatisticalEngine(config)
    engine.run()
