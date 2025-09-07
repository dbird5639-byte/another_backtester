#!/usr/bin/env python3
"""
Minimal Test - Test engine with minimal working example
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from base_engine import BaseEngine, BaseEngineConfig
from core_engine import CoreEngine, CoreEngineConfig

def create_minimal_data():
    """Create minimal test dataset"""
    dates = pd.date_range(start='2024-01-01', periods=50, freq='1H')
    np.random.seed(42)
    
    # Generate simple price data
    price = 100
    prices = []
    for _ in range(50):
        price += np.random.normal(0, 0.01) * price
        prices.append(max(price, 1))  # Ensure positive prices
    
    data = pd.DataFrame({
        'Date': dates,
        'Open': prices,
        'High': [p * 1.01 for p in prices],
        'Low': [p * 0.99 for p in prices],
        'Close': prices,
        'Volume': [1000] * 50
    })
    
    data.set_index('Date', inplace=True)
    return data

def test_minimal_backtest():
    """Test minimal backtest directly"""
    print("🧪 Testing Minimal Backtest...")
    
    # Create test data
    print("📊 Creating minimal test data...")
    test_data = create_minimal_data()
    print(f"Data shape: {test_data.shape}")
    print(f"Data columns: {test_data.columns.tolist()}")
    print(f"Data head:\n{test_data.head()}")
    
    # Test direct backtest
    from backtesting import Backtest, Strategy
    
    class MinimalStrategy(Strategy):
        def init(self):
            pass
        
        def next(self):
            if not self.position:
                self.buy()
    
    print("🎯 Testing direct backtest...")
    try:
        bt = Backtest(test_data, MinimalStrategy, cash=10000, commission=0.002)
        result = bt.run()
        print("✅ Direct backtest successful!")
        print(f"Return: {result['Return [%]']:.2f}%")
        print(f"Sharpe: {result['Sharpe Ratio']:.2f}")
        return True
    except Exception as e:
        print(f"❌ Direct backtest failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_engine_minimal():
    """Test engine with minimal setup"""
    print("🧪 Testing Engine with Minimal Setup...")
    
    # Create test data
    print("📊 Creating minimal test data...")
    test_data = create_minimal_data()
    
    # Create isolated test directory
    test_dir = Path("C:/Users/andre/OneDrive/Desktop/Mastercode/Backtesting/MinimalTestData")
    test_dir.mkdir(parents=True, exist_ok=True)
    test_data.to_csv(test_dir / "minimal_test.csv")
    print(f"✅ Test data saved to: {test_dir / 'minimal_test.csv'}")
    
    # Create minimal strategy
    print("🎯 Creating minimal strategy...")
    test_strategies_dir = Path("C:/Users/andre/OneDrive/Desktop/Mastercode/Backtesting/MinimalTestStrategies")
    test_strategies_dir.mkdir(parents=True, exist_ok=True)
    
    strategy_code = '''#!/usr/bin/env python3
"""
Minimal Test Strategy - Simple buy and hold
"""

from backtesting import Strategy

class MinimalTestStrategy(Strategy):
    def init(self):
        pass
    
    def next(self):
        if not self.position:
            self.buy()
'''
    
    with open(test_strategies_dir / "minimal_test_strategy.py", 'w') as f:
        f.write(strategy_code)
    print(f"✅ Minimal strategy saved to: {test_strategies_dir / 'minimal_test_strategy.py'}")
    
    # Test Core Engine
    print("🚀 Testing Core Engine with minimal setup...")
    config = CoreEngineConfig()
    config.data_path = str(test_dir)
    config.strategies_path = str(test_strategies_dir)
    config.results_path = "C:/Users/andre/OneDrive/Desktop/Mastercode/Backtesting/MinimalTestResults"
    config.parallel_workers = 1
    config.verbose = True
    config.max_data_points = 50
    config.min_data_points = 10
    
    engine = CoreEngine(config)
    
    try:
        print("🔄 Starting engine...")
        engine.run()
        print("✅ Core Engine completed!")
        
        # Check results
        results_dir = Path(config.results_path)
        if results_dir.exists():
            result_folders = [f for f in results_dir.iterdir() if f.is_dir() and f.name.startswith('coreengine_')]
            if result_folders:
                latest_result = max(result_folders, key=lambda x: x.name)
                print(f"📁 Results saved to: {latest_result}")
                
                # Check combined results
                combined_file = latest_result / "combined_results.json"
                if combined_file.exists():
                    import json
                    with open(combined_file, 'r') as f:
                        results = json.load(f)
                    print(f"📊 Found {len(results)} result entries")
                    if results and results[0] is not None:
                        print("📈 Sample result:")
                        sample = results[0]
                        print(f"   - Strategy: {sample.get('strategy_name', 'N/A')}")
                        print(f"   - Data: {sample.get('data_file', 'N/A')}")
                        print(f"   - Return: {sample.get('Return [%]', 'N/A'):.2f}%")
                        print(f"   - Sharpe: {sample.get('Sharpe Ratio', 'N/A'):.2f}")
                    else:
                        print("⚠️ Results are empty or null")
            else:
                print("⚠️ No result folders found")
        else:
            print("⚠️ Results directory not created")
            
    except Exception as e:
        print(f"❌ Error running Core Engine: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # First test direct backtest
    if test_minimal_backtest():
        print("\n" + "="*50)
        # Then test engine
        test_engine_minimal()
    else:
        print("❌ Direct backtest failed, skipping engine test")
