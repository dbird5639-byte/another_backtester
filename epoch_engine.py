#!/usr/bin/env python3
"""
Epoch Engine - Robust backtesting across multiple epochs for stability assessment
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
class EpochEngineConfig(BaseEngineConfig):
    """Configuration for epoch engine"""
    # Epoch parameters
    epochs: int = 20
    shuffle_within_blocks: bool = True
    block_size: int = 50
    min_epochs: int = 5
    
    # Resampling methods
    resampling_method: str = "block_shuffle"  # "block_shuffle", "random_shuffle", "bootstrap"
    preserve_temporal_structure: bool = True
    
    # Bootstrap parameters
    bootstrap_samples: int = 1000
    bootstrap_confidence: float = 0.95
    
    # Robustness analysis
    enable_robustness_metrics: bool = True
    enable_stability_analysis: bool = True
    enable_outlier_detection: bool = True
    
    # Performance optimization
    parallel_workers: int = 2
    skip_existing_results: bool = True
    
    # Results directory handling
    results_subdir_prefix: str = "epoch_backtest"
    
    # Output options
    save_json: bool = True
    save_csv: bool = True
    log_level: str = "INFO"

class EpochEngine(BaseEngine):
    """Epoch engine for robust backtesting across multiple epochs"""
    
    def __init__(self, config: EpochEngineConfig = None):
        super().__init__(config or EpochEngineConfig(), "EpochEngine")
        self.config = self.config  # Type hint for IDE
    
    def epoch_resample(self, data: pd.DataFrame, method: str = None) -> pd.DataFrame:
        """Resample data for epoch analysis"""
        if method is None:
            method = self.config.resampling_method
        
        try:
            if method == "block_shuffle":
                return self.block_shuffle_resample(data)
            elif method == "random_shuffle":
                return self.random_shuffle_resample(data)
            elif method == "bootstrap":
                return self.bootstrap_resample(data)
            else:
                return data.copy()
        except Exception as e:
            self.logger.error(f"Error in epoch resampling: {e}")
            return data.copy()
    
    def block_shuffle_resample(self, data: pd.DataFrame) -> pd.DataFrame:
        """Block shuffle resampling to preserve temporal structure"""
        try:
            if len(data) < self.config.block_size:
                return data.copy()
            
            # Create blocks
            blocks = []
            for i in range(0, len(data), self.config.block_size):
                block = data.iloc[i:i + self.config.block_size]
                if len(block) >= self.config.block_size // 2:  # Minimum block size
                    blocks.append(block)
            
            if not blocks:
                return data.copy()
            
            # Shuffle blocks
            np.random.shuffle(blocks)
            
            # Concatenate blocks
            resampled_data = pd.concat(blocks, ignore_index=False)
            resampled_data = resampled_data.sort_index()
            
            return resampled_data
            
        except Exception as e:
            self.logger.error(f"Error in block shuffle resampling: {e}")
            return data.copy()
    
    def random_shuffle_resample(self, data: pd.DataFrame) -> pd.DataFrame:
        """Random shuffle resampling"""
        try:
            resampled_data = data.copy()
            resampled_data = resampled_data.sample(frac=1)
            resampled_data = resampled_data.sort_index()
            return resampled_data
        except Exception as e:
            self.logger.error(f"Error in random shuffle resampling: {e}")
            return data.copy()
    
    def bootstrap_resample(self, data: pd.DataFrame) -> pd.DataFrame:
        """Bootstrap resampling"""
        try:
            resampled_data = resample(data, n_samples=len(data), replace=True)
            resampled_data = resampled_data.sort_index()
            return resampled_data
        except Exception as e:
            self.logger.error(f"Error in bootstrap resampling: {e}")
            return data.copy()
    
    def run_epoch_analysis(self, data: pd.DataFrame, strategy_class) -> Dict:
        """Run epoch-based analysis"""
        try:
            epoch_results = []
            
            for epoch in range(self.config.epochs):
                # Resample data
                resampled_data = self.epoch_resample(data, self.config.resampling_method)
                
                # Run backtest
                result = self.run_backtest(resampled_data, strategy_class)
                if result:
                    epoch_results.append({
                        'epoch': epoch,
                        'return': result.get('Return [%]', 0),
                        'sharpe': result.get('Sharpe Ratio', 0),
                        'drawdown': result.get('Max. Drawdown [%]', 0),
                        'win_rate': result.get('Win Rate [%]', 0),
                        'profit_factor': result.get('Profit Factor', 0),
                        'trades': result.get('# Trades', 0)
                    })
            
            if not epoch_results:
                return {'epoch_analysis_performed': False, 'error': 'No valid epoch results'}
            
            # Calculate epoch statistics
            returns = [r['return'] for r in epoch_results]
            sharpes = [r['sharpe'] for r in epoch_results]
            drawdowns = [r['drawdown'] for r in epoch_results]
            win_rates = [r['win_rate'] for r in epoch_results]
            profit_factors = [r['profit_factor'] for r in epoch_results]
            trades = [r['trades'] for r in epoch_results]
            
            # Calculate robustness metrics
            robustness_metrics = self.calculate_robustness_metrics(returns, sharpes, drawdowns)
            
            # Calculate stability metrics
            stability_metrics = self.calculate_stability_metrics(returns, sharpes)
            
            # Detect outliers
            outlier_analysis = self.detect_outliers(returns, sharpes, drawdowns)
            
            return {
                'epoch_analysis_performed': True,
                'n_epochs': len(epoch_results),
                'resampling_method': self.config.resampling_method,
                'return': {
                    'mean': np.mean(returns),
                    'std': np.std(returns),
                    'min': np.min(returns),
                    'max': np.max(returns),
                    'median': np.median(returns)
                },
                'sharpe': {
                    'mean': np.mean(sharpes),
                    'std': np.std(sharpes),
                    'min': np.min(sharpes),
                    'max': np.max(sharpes),
                    'median': np.median(sharpes)
                },
                'drawdown': {
                    'mean': np.mean(drawdowns),
                    'std': np.std(drawdowns),
                    'min': np.min(drawdowns),
                    'max': np.max(drawdowns),
                    'median': np.median(drawdowns)
                },
                'win_rate': {
                    'mean': np.mean(win_rates),
                    'std': np.std(win_rates),
                    'min': np.min(win_rates),
                    'max': np.max(win_rates),
                    'median': np.median(win_rates)
                },
                'profit_factor': {
                    'mean': np.mean(profit_factors),
                    'std': np.std(profit_factors),
                    'min': np.min(profit_factors),
                    'max': np.max(profit_factors),
                    'median': np.median(profit_factors)
                },
                'trades': {
                    'mean': np.mean(trades),
                    'std': np.std(trades),
                    'min': np.min(trades),
                    'max': np.max(trades),
                    'median': np.median(trades)
                },
                'robustness_metrics': robustness_metrics,
                'stability_metrics': stability_metrics,
                'outlier_analysis': outlier_analysis,
                'epoch_results': epoch_results
            }
            
        except Exception as e:
            self.logger.error(f"Error in epoch analysis: {e}")
            return {'epoch_analysis_performed': False, 'error': str(e)}
    
    def calculate_robustness_metrics(self, returns: List[float], sharpes: List[float], drawdowns: List[float]) -> Dict:
        """Calculate robustness metrics"""
        try:
            if not returns or len(returns) < 2:
                return {}
            
            # Coefficient of variation (lower is more robust)
            return_cv = np.std(returns) / max(abs(np.mean(returns)), 0.001)
            sharpe_cv = np.std(sharpes) / max(abs(np.mean(sharpes)), 0.001)
            drawdown_cv = np.std(drawdowns) / max(abs(np.mean(drawdowns)), 0.001)
            
            # Success rate (percentage of positive returns)
            success_rate = np.mean([r > 0 for r in returns])
            
            # Consistency score (percentage of returns within 1 std of mean)
            mean_return = np.mean(returns)
            std_return = np.std(returns)
            consistency_score = np.mean([abs(r - mean_return) <= std_return for r in returns])
            
            # Robustness score (combination of metrics)
            robustness_score = (success_rate + consistency_score) / 2 - (return_cv + sharpe_cv) / 4
            
            return {
                'return_cv': return_cv,
                'sharpe_cv': sharpe_cv,
                'drawdown_cv': drawdown_cv,
                'success_rate': success_rate,
                'consistency_score': consistency_score,
                'robustness_score': robustness_score
            }
            
        except Exception as e:
            self.logger.error(f"Error calculating robustness metrics: {e}")
            return {}
    
    def calculate_stability_metrics(self, returns: List[float], sharpes: List[float]) -> Dict:
        """Calculate stability metrics"""
        try:
            if not returns or len(returns) < 3:
                return {}
            
            # Trend analysis
            return_trend = self.calculate_trend(returns)
            sharpe_trend = self.calculate_trend(sharpes)
            
            # Volatility of returns
            return_volatility = np.std(returns)
            
            # Stability score (inverse of volatility)
            stability_score = 1 / (1 + return_volatility)
            
            # Consistency over time
            if len(returns) >= 4:
                first_half = returns[:len(returns)//2]
                second_half = returns[len(returns)//2:]
                consistency = 1 - abs(np.mean(first_half) - np.mean(second_half)) / max(abs(np.mean(returns)), 0.001)
            else:
                consistency = 1.0
            
            return {
                'return_trend': return_trend,
                'sharpe_trend': sharpe_trend,
                'return_volatility': return_volatility,
                'stability_score': stability_score,
                'consistency': consistency
            }
            
        except Exception as e:
            self.logger.error(f"Error calculating stability metrics: {e}")
            return {}
    
    def detect_outliers(self, returns: List[float], sharpes: List[float], drawdowns: List[float]) -> Dict:
        """Detect outliers in the results"""
        try:
            if not returns or len(returns) < 3:
                return {'outliers_detected': False}
            
            # Use IQR method for outlier detection
            def detect_outliers_iqr(values):
                Q1 = np.percentile(values, 25)
                Q3 = np.percentile(values, 75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                return [i for i, v in enumerate(values) if v < lower_bound or v > upper_bound]
            
            return_outliers = detect_outliers_iqr(returns)
            sharpe_outliers = detect_outliers_iqr(sharpes)
            drawdown_outliers = detect_outliers_iqr(drawdowns)
            
            # Overall outlier detection
            all_outliers = set(return_outliers + sharpe_outliers + drawdown_outliers)
            
            return {
                'outliers_detected': len(all_outliers) > 0,
                'return_outliers': return_outliers,
                'sharpe_outliers': sharpe_outliers,
                'drawdown_outliers': drawdown_outliers,
                'total_outliers': len(all_outliers),
                'outlier_percentage': len(all_outliers) / len(returns) * 100
            }
            
        except Exception as e:
            self.logger.error(f"Error detecting outliers: {e}")
            return {'outliers_detected': False}
    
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
        """Run single backtest with epoch analysis"""
        try:
            # Load data and strategy
            data = self.load_data(data_file)
            strategy_class = self.load_strategy(strategy_file)
            
            # Run epoch analysis
            epoch_result = self.run_epoch_analysis(data, strategy_class)
            
            # Run single backtest for comparison
            bt_result = self.run_backtest(data, strategy_class)
            
            # Combine all results
            result = {
                'data_file': data_file,
                'strategy_file': strategy_file,
                'timestamp': datetime.now().isoformat(),
                'epoch_analysis': epoch_result,
                'single_backtest': bt_result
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
    config = EpochEngineConfig()
    config.epochs = 50
    config.resampling_method = "block_shuffle"
    config.parallel_workers = 2
    config.verbose = True
    
    # Create and run engine
    engine = EpochEngine(config)
    engine.run()
