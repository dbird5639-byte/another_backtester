#!/usr/bin/env python3
"""
Core Engine - Fundamental backtesting with comprehensive statistics and quality assessment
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
class CoreEngineConfig(BaseEngineConfig):
    """Configuration for core engine"""
    # Quality assessment
    quality_threshold: float = 0.0
    run_significance_tests: bool = True
    n_permutations: int = 50
    
    # Performance optimization
    parallel_workers: int = 2
    batch_size: int = 10
    
    # Results management
    save_individual_results: bool = True
    save_combined_results: bool = True
    save_summary: bool = True
    
    # Terminal output
    verbose: bool = True
    progress_interval: int = 5
    show_performance_stats: bool = True

class CoreEngine(BaseEngine):
    """Core engine with comprehensive statistics and quality assessment"""
    
    def __init__(self, config: CoreEngineConfig = None):
        super().__init__(config or CoreEngineConfig(), "CoreEngine")
        self.config = self.config  # Type hint for IDE
    
    def calculate_comprehensive_metrics(self, bt_result: Dict) -> Dict[str, float]:
        """Calculate all performance metrics"""
        if bt_result is None:
            return {}
        
        metrics = {}
        
        # Basic metrics from backtesting.py
        metrics['total_return'] = bt_result.get('Return [%]', 0) / 100
        metrics['sharpe_ratio'] = bt_result.get('Sharpe Ratio', 0)
        metrics['max_drawdown'] = bt_result.get('Max. Drawdown [%]', 0) / 100
        metrics['win_rate'] = bt_result.get('Win Rate [%]', 0) / 100
        metrics['profit_factor'] = bt_result.get('Profit Factor', 0)
        metrics['sortino_ratio'] = bt_result.get('Sortino Ratio', 0)
        metrics['calmar_ratio'] = bt_result.get('Calmar Ratio', 0)
        
        # Calculate additional advanced metrics
        metrics['omega_ratio'] = self.calculate_omega_ratio(bt_result)
        metrics['sterling_ratio'] = self.calculate_sterling_ratio(bt_result)
        metrics['burke_ratio'] = self.calculate_burke_ratio(bt_result)
        metrics['pain_index'] = self.calculate_pain_index(bt_result)
        metrics['ulcer_index'] = self.calculate_ulcer_index(bt_result)
        metrics['kappa_ratio'] = self.calculate_kappa_ratio(bt_result)
        metrics['gain_to_pain_ratio'] = self.calculate_gain_to_pain_ratio(bt_result)
        metrics['recovery_factor'] = self.calculate_recovery_factor(bt_result)
        metrics['payoff_ratio'] = self.calculate_payoff_ratio(bt_result)
        metrics['expectancy'] = self.calculate_expectancy(bt_result)
        metrics['kelly_criterion'] = self.calculate_kelly_criterion(bt_result)
        
        return metrics
    
    def calculate_omega_ratio(self, bt_result: Dict, threshold: float = 0) -> float:
        """Calculate Omega ratio"""
        try:
            total_return = bt_result.get('Return [%]', 0) / 100
            max_dd = abs(bt_result.get('Max. Drawdown [%]', 0) / 100)
            
            if max_dd == 0:
                return float('inf') if total_return > threshold else 0
            
            excess_return = total_return - threshold
            if excess_return <= 0:
                return 0
            
            # Approximate using Sharpe ratio and drawdown
            sharpe = bt_result.get('Sharpe Ratio', 0)
            if sharpe > 0:
                return excess_return / max_dd
            else:
                return 0
                
        except:
            return 0
    
    def calculate_sterling_ratio(self, bt_result: Dict) -> float:
        """Calculate Sterling ratio"""
        try:
            total_return = bt_result.get('Return [%]', 0) / 100
            avg_dd = abs(bt_result.get('Avg. Drawdown [%]', 0) / 100)
            
            if avg_dd == 0:
                return float('inf') if total_return > 0 else 0
            
            return total_return / avg_dd
            
        except:
            return 0
    
    def calculate_burke_ratio(self, bt_result: Dict) -> float:
        """Calculate Burke ratio"""
        try:
            total_return = bt_result.get('Return [%]', 0) / 100
            max_dd = abs(bt_result.get('Max. Drawdown [%]', 0) / 100)
            
            if max_dd == 0:
                return float('inf') if total_return > 0 else 0
            
            # Burke ratio uses sum of squared drawdowns
            # Simplified calculation using max drawdown
            return total_return / (max_dd ** 2)
            
        except:
            return 0
    
    def calculate_pain_index(self, bt_result: Dict) -> float:
        """Calculate Pain Index"""
        try:
            return abs(bt_result.get('Avg. Drawdown [%]', 0) / 100)
        except:
            return 0
    
    def calculate_ulcer_index(self, bt_result: Dict) -> float:
        """Calculate Ulcer Index"""
        try:
            max_dd = abs(bt_result.get('Max. Drawdown [%]', 0) / 100)
            avg_dd_duration = bt_result.get('Avg. Drawdown Duration', 0)
            
            if avg_dd_duration == 0:
                return 0
            
            return max_dd / np.sqrt(avg_dd_duration)
            
        except:
            return 0
    
    def calculate_kappa_ratio(self, bt_result: Dict, kappa: int = 3) -> float:
        """Calculate Kappa ratio (higher moments)"""
        try:
            total_return = bt_result.get('Return [%]', 0) / 100
            max_dd = abs(bt_result.get('Max. Drawdown [%]', 0) / 100)
            
            if max_dd == 0:
                return float('inf') if total_return > 0 else 0
            
            return total_return / (max_dd ** kappa)
            
        except:
            return 0
    
    def calculate_gain_to_pain_ratio(self, bt_result: Dict) -> float:
        """Calculate Gain to Pain ratio"""
        try:
            total_return = bt_result.get('Return [%]', 0) / 100
            max_dd = abs(bt_result.get('Max. Drawdown [%]', 0) / 100)
            
            if max_dd == 0:
                return float('inf') if total_return > 0 else 0
            
            return total_return / max_dd
            
        except:
            return 0
    
    def calculate_recovery_factor(self, bt_result: Dict) -> float:
        """Calculate Recovery Factor"""
        try:
            total_return = bt_result.get('Return [%]', 0) / 100
            max_dd = abs(bt_result.get('Max. Drawdown [%]', 0) / 100)
            
            if max_dd == 0:
                return float('inf') if total_return > 0 else 0
            
            return total_return / max_dd
            
        except:
            return 0
    
    def calculate_payoff_ratio(self, bt_result: Dict) -> float:
        """Calculate Payoff ratio"""
        try:
            best_trade = bt_result.get('Best Trade [%]', 0) / 100
            worst_trade = abs(bt_result.get('Worst Trade [%]', 0) / 100)
            
            if worst_trade == 0:
                return float('inf') if best_trade > 0 else 0
            
            return best_trade / worst_trade
            
        except:
            return 0
    
    def calculate_expectancy(self, bt_result: Dict) -> float:
        """Calculate Expectancy"""
        try:
            return bt_result.get('Expectancy [%]', 0) / 100
        except:
            return 0
    
    def calculate_kelly_criterion(self, bt_result: Dict) -> float:
        """Calculate Kelly Criterion"""
        try:
            win_rate = bt_result.get('Win Rate [%]', 0) / 100
            avg_win = bt_result.get('Best Trade [%]', 0) / 100
            avg_loss = abs(bt_result.get('Worst Trade [%]', 0) / 100)
            
            if avg_loss == 0:
                return 0
            
            # Kelly = (bp - q) / b
            # where b = avg_win/avg_loss, p = win_rate, q = 1 - win_rate
            b = avg_win / avg_loss
            p = win_rate
            q = 1 - win_rate
            
            kelly = (b * p - q) / b
            return max(0, min(kelly, 1))  # Clamp between 0 and 1
            
        except:
            return 0
    
    def calculate_quality_score(self, metrics: Dict[str, float]) -> float:
        """Calculate comprehensive quality score"""
        score = 0.0
        
        # Return quality (30% weight)
        total_return = metrics.get('total_return', 0)
        if total_return > 0.2: score += 3.0
        elif total_return > 0.1: score += 2.0
        elif total_return > 0.05: score += 1.0
        elif total_return > 0: score += 0.5
        
        # Sharpe ratio quality (25% weight)
        sharpe = metrics.get('sharpe_ratio', 0)
        if sharpe > 2.0: score += 2.5
        elif sharpe > 1.5: score += 2.0
        elif sharpe > 1.0: score += 1.5
        elif sharpe > 0.5: score += 1.0
        elif sharpe > 0: score += 0.5
        
        # Drawdown quality (20% weight)
        max_dd = abs(metrics.get('max_drawdown', 1.0))
        if max_dd < 0.05: score += 2.0
        elif max_dd < 0.1: score += 1.5
        elif max_dd < 0.2: score += 1.0
        elif max_dd < 0.3: score += 0.5
        
        # Win rate quality (15% weight)
        win_rate = metrics.get('win_rate', 0)
        if win_rate > 0.7: score += 1.5
        elif win_rate > 0.6: score += 1.0
        elif win_rate > 0.5: score += 0.5
        
        # Advanced metrics quality (10% weight)
        omega = metrics.get('omega_ratio', 0)
        if omega > 2.0: score += 1.0
        elif omega > 1.5: score += 0.5
        
        return min(score, 10.0)  # Cap at 10
    
    def run_permutation_test(self, data: pd.DataFrame, strategy_class, n_permutations: int = 50) -> Dict:
        """Run permutation test for significance"""
        try:
            # Run original backtest
            original_result = self.run_backtest(data, strategy_class)
            if original_result is None:
                return {'significant': False, 'p_value': 1.0, 'original_sharpe': 0}
            
            original_sharpe = original_result.get('Sharpe Ratio', 0)
            
            # Run permutation tests
            permuted_sharpes = []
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
            
            if not permuted_sharpes:
                return {'significant': False, 'p_value': 1.0, 'original_sharpe': original_sharpe}
            
            # Calculate p-value
            p_value = np.mean(np.array(permuted_sharpes) >= original_sharpe)
            significant = p_value < 0.05
            
            return {
                'significant': significant,
                'p_value': p_value,
                'original_sharpe': original_sharpe,
                'permuted_sharpes': permuted_sharpes
            }
            
        except Exception as e:
            self.logger.error(f"Error in permutation test: {e}")
            return {'significant': False, 'p_value': 1.0, 'original_sharpe': 0}
    
    def run_single_backtest(self, data_file: str, strategy_file: str) -> Dict:
        """Run single backtest with comprehensive analysis"""
        try:
            # Load data and strategy
            data = self.load_data(data_file)
            strategy_class = self.load_strategy(strategy_file)
            
            # Run backtest
            bt_result = self.run_backtest(data, strategy_class)
            if bt_result is None:
                return None
            
            # Calculate comprehensive metrics
            metrics = self.calculate_comprehensive_metrics(bt_result)
            
            # Calculate quality score
            quality_score = self.calculate_quality_score(metrics)
            
            # Run significance test if enabled
            significance_result = None
            if self.config.run_significance_tests:
                significance_result = self.run_permutation_test(data, strategy_class, self.config.n_permutations)
            
            # Combine all results
            result = {
                'data_file': data_file,
                'strategy_file': strategy_file,
                'timestamp': datetime.now().isoformat(),
                'quality_score': quality_score,
                'significance_test': significance_result,
                **bt_result,
                **metrics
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
                
                # Filter results by quality threshold
                if self.config.quality_threshold > 0:
                    high_quality_results = [
                        r for r in self.results 
                        if r and r.get('quality_score', 0) >= self.config.quality_threshold
                    ]
                    self.logger.info(f"High quality results (score >= {self.config.quality_threshold}): {len(high_quality_results)}")
            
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
    config = CoreEngineConfig()
    config.parallel_workers = 2
    config.quality_threshold = 5.0
    config.n_permutations = 50
    config.verbose = True
    
    # Create and run engine
    engine = CoreEngine(config)
    engine.run()
