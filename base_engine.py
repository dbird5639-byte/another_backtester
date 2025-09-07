#!/usr/bin/env python3
"""
Base Engine - Common functionality for all backtesting engines
Built on top of backtesting.py library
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

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore", message="A contingent SL/TP order would execute in the same bar*")
warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"backtesting\._stats")
warnings.filterwarnings("ignore", message="divide by zero encountered in scalar divide", category=RuntimeWarning)

@dataclass
class BaseEngineConfig:
    """Base configuration for all engines"""
    # Paths
    data_path: str = r"C:\Users\andre\OneDrive\Desktop\Mastercode\Backtesting\Data"
    strategies_path: str = r"C:\Users\andre\OneDrive\Desktop\Mastercode\Backtesting\Strategies"
    results_path: str = r"C:\Users\andre\OneDrive\Desktop\Mastercode\Backtesting\Results"
    
    # Backtesting parameters
    initial_cash: float = 10000.0
    commission: float = 0.002
    backtest_timeout: int = 300  # 5 minutes
    
    # Data handling
    min_data_points: int = 50
    max_data_points: int = 5000
    truncate_excess_data: bool = True
    truncate_side: str = "tail"  # "tail" or "head"
    
    # Performance optimization
    parallel_workers: int = 2
    skip_existing_results: bool = True
    batch_size: int = 10  # Process results in batches
    
    # Results management
    save_individual_results: bool = True  # Save per strategy per data file
    save_combined_results: bool = True    # Save combined results
    save_summary: bool = True            # Save summary statistics
    
    # Terminal output
    verbose: bool = True
    progress_interval: int = 5  # Show progress every N completions
    show_performance_stats: bool = True
    
    # Output options
    save_json: bool = True
    save_csv: bool = True
    log_level: str = "INFO"

class BaseEngine:
    """Base class for all backtesting engines with common functionality"""
    
    def __init__(self, config: BaseEngineConfig, engine_name: str = "BaseEngine"):
        self.config = config
        self.engine_name = engine_name
        self.setup_logging()
        self.results = []
        self.start_time = None
        self.processed_count = 0
        self.total_combinations = 0
        
    def setup_logging(self):
        """Setup logging configuration"""
        log_level = getattr(logging, self.config.log_level.upper(), logging.INFO)
        
        # Create formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(levelname)s - [%(name)s] - %(message)s'
        )
        
        # Setup logger
        self.logger = logging.getLogger(f"{self.engine_name}")
        self.logger.setLevel(log_level)
        
        # Clear existing handlers
        self.logger.handlers.clear()
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(log_level)
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)
        
        # File handler
        log_file = f"{self.engine_name.lower()}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)
    
    def load_data(self, data_file: str) -> pd.DataFrame:
        """Load and validate data file"""
        try:
            data_path = Path(self.config.data_path) / data_file
            if not data_path.exists():
                raise FileNotFoundError(f"Data file not found: {data_path}")
            
            # Load data
            if data_file.endswith('.csv'):
                df = pd.read_csv(data_path)
            else:
                raise ValueError(f"Unsupported file format: {data_file}")
            
            # Validate required columns
            required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
            missing_columns = [col for col in required_columns if col not in df.columns]
            if missing_columns:
                raise ValueError(f"Missing required columns: {missing_columns}")
            
            # Convert to datetime index if not already
            if not isinstance(df.index, pd.DatetimeIndex):
                if 'Date' in df.columns:
                    df['Date'] = pd.to_datetime(df['Date'])
                    df.set_index('Date', inplace=True)
                elif 'Time' in df.columns:
                    df['Time'] = pd.to_datetime(df['Time'])
                    df.set_index('Time', inplace=True)
            
            # Validate data length
            if len(df) < self.config.min_data_points:
                raise ValueError(f"Data too short: {len(df)} < {self.config.min_data_points}")
            
            # Truncate if too long
            if len(df) > self.config.max_data_points and self.config.truncate_excess_data:
                if self.config.truncate_side == "tail":
                    df = df.tail(self.config.max_data_points)
                else:
                    df = df.head(self.config.max_data_points)
                self.logger.info(f"Truncated data to {len(df)} points")
            
            # Clean data
            df = df.dropna()
            df = df[df['Volume'] > 0]  # Remove zero volume bars
            
            self.logger.info(f"Loaded data: {len(df)} bars from {df.index[0]} to {df.index[-1]}")
            return df
            
        except Exception as e:
            self.logger.error(f"Error loading data file {data_file}: {e}")
            raise
    
    def load_strategy(self, strategy_file: str):
        """Load strategy from file"""
        try:
            strategy_path = Path(self.config.strategies_path) / strategy_file
            if not strategy_path.exists():
                raise FileNotFoundError(f"Strategy file not found: {strategy_path}")
            
            # Import strategy module
            spec = importlib.util.spec_from_file_location("strategy", strategy_path)
            strategy_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(strategy_module)
            
            # Find Strategy class
            strategy_class = None
            for name, obj in inspect.getmembers(strategy_module):
                if inspect.isclass(obj) and name.endswith('Strategy'):
                    strategy_class = obj
                    break
            
            if strategy_class is None:
                raise ValueError(f"No Strategy class found in {strategy_file}")
            
            self.logger.info(f"Loaded strategy: {strategy_class.__name__}")
            return strategy_class
            
        except Exception as e:
            self.logger.error(f"Error loading strategy file {strategy_file}: {e}")
            raise
    
    def run_backtest(self, data: pd.DataFrame, strategy_class) -> Dict:
        """Run single backtest using backtesting.py"""
        try:
            # Create backtest instance
            bt = Backtest(
                data,
                strategy_class,
                cash=self.config.initial_cash,
                commission=self.config.commission
            )
            
            # Run backtest with timeout
            result = bt.run()
            
            # Convert result to dictionary
            bt_dict = {
                'Return [%]': result['Return [%]'],
                'Buy & Hold Return [%]': result['Buy & Hold Return [%]'],
                'Max. Drawdown [%]': result['Max. Drawdown [%]'],
                'Avg. Drawdown [%]': result['Avg. Drawdown [%]'],
                'Max. Drawdown Duration': result['Max. Drawdown Duration'],
                'Avg. Drawdown Duration': result['Avg. Drawdown Duration'],
                '# Trades': result['# Trades'],
                'Win Rate [%]': result['Win Rate [%]'],
                'Best Trade [%]': result['Best Trade [%]'],
                'Worst Trade [%]': result['Worst Trade [%]'],
                'Avg. Trade [%]': result['Avg. Trade [%]'],
                'Max. Trade Duration': result['Max. Trade Duration'],
                'Avg. Trade Duration': result['Avg. Trade Duration'],
                'Profit Factor': result['Profit Factor'],
                'Expectancy [%]': result['Expectancy [%]'],
                'SQN': result['SQN'],
                'Sharpe Ratio': result['Sharpe Ratio'],
                'Sortino Ratio': result['Sortino Ratio'],
                'Calmar Ratio': result['Calmar Ratio']
            }
            
            return bt_dict
            
        except Exception as e:
            self.logger.error(f"Error running backtest: {e}")
            return None
    
    def calculate_advanced_metrics(self, bt_result: Dict) -> Dict[str, float]:
        """Calculate advanced performance metrics"""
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
        
        # Calculate additional metrics
        metrics['omega_ratio'] = self.calculate_omega_ratio(bt_result)
        metrics['sterling_ratio'] = self.calculate_sterling_ratio(bt_result)
        metrics['burke_ratio'] = self.calculate_burke_ratio(bt_result)
        metrics['pain_index'] = self.calculate_pain_index(bt_result)
        metrics['ulcer_index'] = self.calculate_ulcer_index(bt_result)
        
        return metrics
    
    def calculate_omega_ratio(self, bt_result: Dict, threshold: float = 0) -> float:
        """Calculate Omega ratio"""
        try:
            # This is a simplified calculation
            # In practice, you'd need the actual returns series
            total_return = bt_result.get('Return [%]', 0) / 100
            max_dd = abs(bt_result.get('Max. Drawdown [%]', 0) / 100)
            
            if max_dd == 0:
                return float('inf') if total_return > threshold else 0
            
            # Simplified Omega calculation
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
            # Pain Index is the average drawdown
            return abs(bt_result.get('Avg. Drawdown [%]', 0) / 100)
        except:
            return 0
    
    def calculate_ulcer_index(self, bt_result: Dict) -> float:
        """Calculate Ulcer Index"""
        try:
            # Ulcer Index is related to drawdown duration and severity
            max_dd = abs(bt_result.get('Max. Drawdown [%]', 0) / 100)
            avg_dd_duration = bt_result.get('Avg. Drawdown Duration', 0)
            
            if avg_dd_duration == 0:
                return 0
            
            # Simplified Ulcer Index calculation
            return max_dd / np.sqrt(avg_dd_duration)
            
        except:
            return 0
    
    def save_results(self, results: List[Dict], engine_name: str):
        """Save results to organized directory structure"""
        try:
            # Create results directory
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            results_dir = Path(self.config.results_path) / f"{engine_name.lower()}_{timestamp}"
            results_dir.mkdir(parents=True, exist_ok=True)
            
            if self.config.save_individual_results:
                individual_dir = results_dir / "individual_results"
                individual_dir.mkdir(exist_ok=True)
                
                for i, result in enumerate(results):
                    if result:
                        if self.config.save_json:
                            with open(individual_dir / f"result_{i}.json", 'w') as f:
                                json.dump(result, f, indent=2, default=str)
                        
                        if self.config.save_csv:
                            df = pd.DataFrame([result])
                            df.to_csv(individual_dir / f"result_{i}.csv", index=False)
            
            if self.config.save_combined_results and results:
                if self.config.save_json:
                    with open(results_dir / "combined_results.json", 'w') as f:
                        json.dump(results, f, indent=2, default=str)
                
                if self.config.save_csv:
                    df = pd.DataFrame(results)
                    df.to_csv(results_dir / "combined_results.csv", index=False)
            
            if self.config.save_summary and results:
                summary = self.calculate_summary(results)
                with open(results_dir / "summary.json", 'w') as f:
                    json.dump(summary, f, indent=2, default=str)
            
            self.logger.info(f"Results saved to: {results_dir}")
            return results_dir
            
        except Exception as e:
            self.logger.error(f"Error saving results: {e}")
            return None
    
    def calculate_summary(self, results: List[Dict]) -> Dict:
        """Calculate summary statistics"""
        if not results:
            return {}
        
        # Filter out None results
        valid_results = [r for r in results if r is not None]
        if not valid_results:
            return {}
        
        summary = {
            'total_strategies': len(valid_results),
            'successful_backtests': len(valid_results),
            'failed_backtests': len(results) - len(valid_results),
            'timestamp': datetime.now().isoformat()
        }
        
        # Calculate averages for key metrics
        key_metrics = ['Return [%]', 'Sharpe Ratio', 'Max. Drawdown [%]', 'Win Rate [%]']
        for metric in key_metrics:
            values = [r.get(metric, 0) for r in valid_results if metric in r]
            if values:
                summary[f'avg_{metric.lower().replace(" ", "_").replace("[%]", "pct")}'] = np.mean(values)
                summary[f'std_{metric.lower().replace(" ", "_").replace("[%]", "pct")}'] = np.std(values)
                summary[f'min_{metric.lower().replace(" ", "_").replace("[%]", "pct")}'] = np.min(values)
                summary[f'max_{metric.lower().replace(" ", "_").replace("[%]", "pct")}'] = np.max(values)
        
        return summary
    
    def display_summary(self, results: List[Dict]):
        """Display results summary in terminal"""
        if not results:
            print("No results to display")
            return
        
        valid_results = [r for r in results if r is not None]
        if not valid_results:
            print("No valid results to display")
            return
        
        print(f"\n{'='*60}")
        print(f"{self.engine_name} - Results Summary")
        print(f"{'='*60}")
        print(f"Total Strategies: {len(results)}")
        print(f"Successful Backtests: {len(valid_results)}")
        print(f"Failed Backtests: {len(results) - len(valid_results)}")
        
        if valid_results:
            # Calculate and display key metrics
            returns = [r.get('Return [%]', 0) for r in valid_results]
            sharpes = [r.get('Sharpe Ratio', 0) for r in valid_results]
            drawdowns = [r.get('Max. Drawdown [%]', 0) for r in valid_results]
            win_rates = [r.get('Win Rate [%]', 0) for r in valid_results]
            
            print(f"\nPerformance Metrics:")
            print(f"  Average Return: {np.mean(returns):.2f}%")
            print(f"  Average Sharpe: {np.mean(sharpes):.3f}")
            print(f"  Average Max DD: {np.mean(drawdowns):.2f}%")
            print(f"  Average Win Rate: {np.mean(win_rates):.2f}%")
            
            print(f"\nBest Performing Strategy:")
            best_idx = np.argmax(returns)
            best_result = valid_results[best_idx]
            print(f"  Return: {best_result.get('Return [%]', 0):.2f}%")
            print(f"  Sharpe: {best_result.get('Sharpe Ratio', 0):.3f}")
            print(f"  Max DD: {best_result.get('Max. Drawdown [%]', 0):.2f}%")
        
        print(f"{'='*60}")
    
    def run(self):
        """Main run method - to be implemented by subclasses"""
        raise NotImplementedError("Subclasses must implement the run method")
