#!/usr/bin/env python3
"""
Risk Engine - Advanced backtesting with comprehensive risk management features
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
from itertools import product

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
class RiskEngineConfig(BaseEngineConfig):
    """Configuration for risk engine"""
    # Risk management parameters
    stop_loss_pct: float = 0.02  # 2%
    take_profit_pct: float = 0.04  # 4%
    trailing_stop_pct: float = 0.015  # 1.5%
    position_size_pct: float = 0.02  # 2% of equity per trade
    max_consecutive_losses: int = 5
    max_drawdown_pct: float = 0.20  # 20%
    
    # Risk management features
    enable_position_sizing: bool = True
    enable_stop_loss: bool = True
    enable_take_profit: bool = True
    enable_trailing_stop: bool = True
    enable_drawdown_protection: bool = True
    enable_consecutive_loss_protection: bool = True
    
    # Walkforward optimization
    enable_walkforward_optimization: bool = True
    walkforward_train_size: int = 700
    walkforward_test_size: int = 300
    walkforward_step_size: int = 300
    walkforward_min_total_size: int = 300
    walkforward_selection_criterion: str = "combined"  # "oos", "is", "combined"
    walkforward_window_mode: str = "rolling"  # "rolling", "expanding"
    
    # Parameter optimization ranges
    stop_loss_range: List[float] = None
    take_profit_range: List[float] = None
    position_size_range: List[float] = None
    trailing_stop_range: List[float] = None
    
    # Performance optimization
    parallel_workers: int = 2
    skip_existing_results: bool = True
    max_parameter_combinations: int = 50
    max_walkforward_windows: int = 20
    
    # Results directory handling
    results_subdir_prefix: str = "risk_backtest"
    
    # Output options
    save_json: bool = True
    save_csv: bool = True
    log_level: str = "INFO"

@dataclass
class RiskParameterSet:
    """A set of risk parameters for optimization"""
    stop_loss_pct: float
    take_profit_pct: float
    position_size_pct: float
    trailing_stop_pct: float
    
    def to_dict(self) -> Dict[str, float]:
        return {
            'stop_loss_pct': self.stop_loss_pct,
            'take_profit_pct': self.take_profit_pct,
            'position_size_pct': self.position_size_pct,
            'trailing_stop_pct': self.trailing_stop_pct
        }

class RiskEngine(BaseEngine):
    """Risk engine with advanced risk management features"""
    
    def __init__(self, config: RiskEngineConfig = None):
        super().__init__(config or RiskEngineConfig(), "RiskEngine")
        self.config = self.config  # Type hint for IDE
        
        # Set default parameter ranges if not provided
        if self.config.stop_loss_range is None:
            self.config.stop_loss_range = [0.01, 0.02, 0.03, 0.05]
        if self.config.take_profit_range is None:
            self.config.take_profit_range = [0.02, 0.04, 0.06, 0.08]
        if self.config.position_size_range is None:
            self.config.position_size_range = [0.01, 0.02, 0.03, 0.05]
        if self.config.trailing_stop_range is None:
            self.config.trailing_stop_range = [0.01, 0.015, 0.02, 0.025]
    
    def calculate_kelly_criterion(self, win_rate: float, avg_win: float, avg_loss: float) -> float:
        """Calculate Kelly Criterion for position sizing"""
        try:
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
    
    def calculate_var(self, returns: pd.Series, confidence_level: float = 0.05) -> float:
        """Calculate Value at Risk (VaR)"""
        try:
            return np.percentile(returns, confidence_level * 100)
        except:
            return 0
    
    def calculate_cvar(self, returns: pd.Series, confidence_level: float = 0.05) -> float:
        """Calculate Conditional Value at Risk (CVaR)"""
        try:
            var = self.calculate_var(returns, confidence_level)
            return returns[returns <= var].mean()
        except:
            return 0
    
    def calculate_risk_metrics(self, bt_result: Dict, returns: pd.Series = None) -> Dict[str, float]:
        """Calculate comprehensive risk metrics"""
        if bt_result is None:
            return {}
        
        metrics = {}
        
        # Basic risk metrics
        metrics['max_drawdown'] = bt_result.get('Max. Drawdown [%]', 0) / 100
        metrics['avg_drawdown'] = bt_result.get('Avg. Drawdown [%]', 0) / 100
        metrics['max_dd_duration'] = bt_result.get('Max. Drawdown Duration', 0)
        metrics['avg_dd_duration'] = bt_result.get('Avg. Drawdown Duration', 0)
        
        # VaR and CVaR
        if returns is not None:
            metrics['var_5pct'] = self.calculate_var(returns, 0.05)
            metrics['var_1pct'] = self.calculate_var(returns, 0.01)
            metrics['cvar_5pct'] = self.calculate_cvar(returns, 0.05)
            metrics['cvar_1pct'] = self.calculate_cvar(returns, 0.01)
        
        # Kelly Criterion
        win_rate = bt_result.get('Win Rate [%]', 0) / 100
        best_trade = bt_result.get('Best Trade [%]', 0) / 100
        worst_trade = abs(bt_result.get('Worst Trade [%]', 0) / 100)
        metrics['kelly_criterion'] = self.calculate_kelly_criterion(win_rate, best_trade, worst_trade)
        
        # Risk-adjusted returns
        total_return = bt_result.get('Return [%]', 0) / 100
        sharpe = bt_result.get('Sharpe Ratio', 0)
        sortino = bt_result.get('Sortino Ratio', 0)
        
        metrics['return_per_drawdown'] = total_return / max(abs(metrics['max_drawdown']), 0.001)
        metrics['sharpe_ratio'] = sharpe
        metrics['sortino_ratio'] = sortino
        
        # Consecutive losses
        metrics['consecutive_losses'] = self.calculate_consecutive_losses(bt_result)
        
        return metrics
    
    def calculate_consecutive_losses(self, bt_result: Dict) -> int:
        """Calculate maximum consecutive losses"""
        try:
            # This is a simplified calculation
            # In practice, you'd need the actual trade sequence
            win_rate = bt_result.get('Win Rate [%]', 0) / 100
            total_trades = bt_result.get('# Trades', 0)
            
            if total_trades == 0 or win_rate == 1:
                return 0
            
            # Approximate using binomial distribution
            # Expected max consecutive losses = log(n) / log(1/p) where p = win_rate
            if win_rate > 0:
                return int(np.log(total_trades) / np.log(1 / win_rate))
            else:
                return total_trades
                
        except:
            return 0
    
    def apply_risk_management(self, data: pd.DataFrame, risk_params: RiskParameterSet) -> pd.DataFrame:
        """Apply risk management rules to data"""
        try:
            # This is a simplified implementation
            # In practice, you'd modify the strategy to include risk management
            
            # Create a copy of the data
            risk_data = data.copy()
            
            # Add risk management columns
            risk_data['stop_loss'] = risk_data['Close'] * (1 - risk_params.stop_loss_pct)
            risk_data['take_profit'] = risk_data['Close'] * (1 + risk_params.take_profit_pct)
            risk_data['position_size'] = risk_params.position_size_pct
            
            return risk_data
            
        except Exception as e:
            self.logger.error(f"Error applying risk management: {e}")
            return data
    
    def run_walkforward_optimization(self, data: pd.DataFrame, strategy_class, risk_params: RiskParameterSet) -> Dict:
        """Run walkforward optimization"""
        try:
            if not self.config.enable_walkforward_optimization:
                return {'optimization_performed': False}
            
            total_size = len(data)
            if total_size < self.config.walkforward_min_total_size:
                self.logger.warning("Data too short for walkforward optimization")
                return {'optimization_performed': False}
            
            train_size = self.config.walkforward_train_size
            test_size = self.config.walkforward_test_size
            step_size = self.config.walkforward_step_size
            
            walkforward_results = []
            window_count = 0
            
            for start_idx in range(0, total_size - train_size - test_size + 1, step_size):
                if window_count >= self.config.max_walkforward_windows:
                    break
                
                # Define train and test periods
                train_end = start_idx + train_size
                test_start = train_end
                test_end = min(test_start + test_size, total_size)
                
                if test_end - test_start < test_size // 2:  # Minimum test size
                    break
                
                # Split data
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
                
                # Store results
                walkforward_results.append({
                    'window': window_count,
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
                
                window_count += 1
            
            if not walkforward_results:
                return {'optimization_performed': False, 'error': 'No valid windows'}
            
            # Calculate walkforward statistics
            train_returns = [r['train_return'] for r in walkforward_results]
            test_returns = [r['test_return'] for r in walkforward_results]
            train_sharpes = [r['train_sharpe'] for r in walkforward_results]
            test_sharpes = [r['test_sharpe'] for r in walkforward_results]
            
            walkforward_stats = {
                'optimization_performed': True,
                'total_windows': len(walkforward_results),
                'avg_train_return': np.mean(train_returns),
                'avg_test_return': np.mean(test_returns),
                'avg_train_sharpe': np.mean(train_sharpes),
                'avg_test_sharpe': np.mean(test_sharpes),
                'return_stability': 1 - (np.std(test_returns) / max(abs(np.mean(test_returns)), 0.001)),
                'sharpe_stability': 1 - (np.std(test_sharpes) / max(abs(np.mean(test_sharpes)), 0.001)),
                'performance_degradation': np.mean(train_returns) - np.mean(test_returns),
                'overfitting_score': (np.mean(train_returns) - np.mean(test_returns)) / max(abs(np.mean(train_returns)), 0.001)
            }
            
            return walkforward_stats
            
        except Exception as e:
            self.logger.error(f"Error in walkforward optimization: {e}")
            return {'optimization_performed': False, 'error': str(e)}
    
    def generate_parameter_combinations(self) -> List[RiskParameterSet]:
        """Generate parameter combinations for optimization"""
        combinations = []
        
        for stop_loss in self.config.stop_loss_range:
            for take_profit in self.config.take_profit_range:
                for position_size in self.config.position_size_range:
                    for trailing_stop in self.config.trailing_stop_range:
                        combinations.append(RiskParameterSet(
                            stop_loss_pct=stop_loss,
                            take_profit_pct=take_profit,
                            position_size_pct=position_size,
                            trailing_stop_pct=trailing_stop
                        ))
        
        # Limit combinations if too many
        if len(combinations) > self.config.max_parameter_combinations:
            # Sample randomly
            import random
            combinations = random.sample(combinations, self.config.max_parameter_combinations)
        
        return combinations
    
    def run_single_backtest(self, data_file: str, strategy_file: str, risk_params: RiskParameterSet = None) -> Dict:
        """Run single backtest with risk management"""
        try:
            # Load data and strategy
            data = self.load_data(data_file)
            strategy_class = self.load_strategy(strategy_file)
            
            # Apply risk management if parameters provided
            if risk_params:
                data = self.apply_risk_management(data, risk_params)
            
            # Run backtest
            bt_result = self.run_backtest(data, strategy_class)
            if bt_result is None:
                return None
            
            # Calculate risk metrics
            risk_metrics = self.calculate_risk_metrics(bt_result)
            
            # Run walkforward optimization
            walkforward_result = self.run_walkforward_optimization(data, strategy_class, risk_params or RiskParameterSet(0.02, 0.04, 0.02, 0.015))
            
            # Combine all results
            result = {
                'data_file': data_file,
                'strategy_file': strategy_file,
                'timestamp': datetime.now().isoformat(),
                'risk_parameters': risk_params.to_dict() if risk_params else {},
                'walkforward_optimization': walkforward_result,
                **bt_result,
                **risk_metrics
            }
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error in single backtest {data_file}/{strategy_file}: {e}")
            return None
    
    def run_parameter_optimization(self, data_file: str, strategy_file: str) -> Dict:
        """Run parameter optimization for a single data/strategy combination"""
        try:
            combinations = self.generate_parameter_combinations()
            optimization_results = []
            
            self.logger.info(f"Running parameter optimization with {len(combinations)} combinations")
            
            for i, risk_params in enumerate(combinations):
                result = self.run_single_backtest(data_file, strategy_file, risk_params)
                if result:
                    optimization_results.append(result)
                
                if self.config.verbose and (i + 1) % 10 == 0:
                    self.logger.info(f"Optimization progress: {i + 1}/{len(combinations)}")
            
            if not optimization_results:
                return {'optimization_performed': False, 'error': 'No valid results'}
            
            # Find best parameters
            best_result = max(optimization_results, key=lambda x: x.get('Return [%]', 0))
            
            return {
                'optimization_performed': True,
                'total_combinations': len(combinations),
                'valid_results': len(optimization_results),
                'best_parameters': best_result['risk_parameters'],
                'best_return': best_result.get('Return [%]', 0),
                'best_sharpe': best_result.get('Sharpe Ratio', 0),
                'best_drawdown': best_result.get('Max. Drawdown [%]', 0),
                'all_results': optimization_results
            }
            
        except Exception as e:
            self.logger.error(f"Error in parameter optimization: {e}")
            return {'optimization_performed': False, 'error': str(e)}
    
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
            
            # Run parameter optimization for each combination
            for data_file in data_files:
                for strategy_file in strategy_files:
                    self.logger.info(f"Running risk analysis for {data_file}/{strategy_file}")
                    
                    # Run parameter optimization
                    optimization_result = self.run_parameter_optimization(data_file, strategy_file)
                    
                    # Add to results
                    result = {
                        'data_file': data_file,
                        'strategy_file': strategy_file,
                        'timestamp': datetime.now().isoformat(),
                        'parameter_optimization': optimization_result
                    }
                    
                    self.results.append(result)
                    self.processed_count += 1
            
            # Save results
            if self.results:
                results_dir = self.save_results(self.results, self.engine_name)
                self.display_summary(self.results)
            
            # Performance stats
            if self.config.show_performance_stats:
                elapsed_time = time.time() - self.start_time
                self.logger.info(f"Total time: {elapsed_time:.2f} seconds")
                self.logger.info(f"Combinations per second: {self.processed_count / elapsed_time:.2f}")
            
        except Exception as e:
            self.logger.error(f"Error in {self.engine_name}: {e}")
            raise

# Example usage
if __name__ == "__main__":
    # Create configuration
    config = RiskEngineConfig()
    config.enable_walkforward_optimization = True
    config.max_parameter_combinations = 25
    config.parallel_workers = 2
    config.verbose = True
    
    # Create and run engine
    engine = RiskEngine(config)
    engine.run()
