#!/usr/bin/env python3
"""
Simple Test - Test engine with only working strategies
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

def create_test_data():
    """Create a small test dataset"""
    dates = pd.date_range(start='2024-01-01', periods=100, freq='1H')
    np.random.seed(42)
    
    # Generate realistic price data
    price = 100
    prices = []
    for _ in range(100):
        price += np.random.normal(0, 0.02) * price
        prices.append(price)
    
    data = pd.DataFrame({
        'Date': dates,
        'Open': prices,
        'High': [p * (1 + abs(np.random.normal(0, 0.01))) for p in prices],
        'Low': [p * (1 - abs(np.random.normal(0, 0.01))) for p in prices],
        'Close': prices,
        'Volume': np.random.randint(1000, 10000, 100)
    })
    
    data.set_index('Date', inplace=True)
    return data

def create_working_strategy():
    """Create a simple working strategy"""
    from backtesting import Strategy
    
    class WorkingTestStrategy(Strategy):
        def init(self):
            self.sma = self.I(lambda: self.data.Close.rolling(20).mean())
        
        def next(self):
            if len(self.data) < 20:
                return
            
            if not self.position and self.data.Close[-1] > self.sma[-1]:
                self.buy()
            elif self.position and self.data.Close[-1] < self.sma[-1]:
                self.sell()
    
    return WorkingTestStrategy

def test_engine_isolated():
    """Test the engine with only working strategies"""
    print("🧪 Testing Engine with Working Strategies Only...")
    
    # Create test data
    print("📊 Creating test data...")
    test_data = create_test_data()
    
    # Create isolated test directory
    test_dir = Path("C:/Users/andre/OneDrive/Desktop/Mastercode/Backtesting/TestData")
    test_dir.mkdir(parents=True, exist_ok=True)
    test_data.to_csv(test_dir / "test_data.csv")
    print(f"✅ Test data saved to: {test_dir / 'test_data.csv'}")
    
    # Create working strategy
    print("🎯 Creating working strategy...")
    working_strategy = create_working_strategy()
    
    # Save working strategy
    test_strategies_dir = Path("C:/Users/andre/OneDrive/Desktop/Mastercode/Backtesting/TestStrategies")
    test_strategies_dir.mkdir(parents=True, exist_ok=True)
    
    strategy_code = '''#!/usr/bin/env python3
"""
Working Test Strategy - Simple moving average crossover
"""

import pandas as pd
import numpy as np
from backtesting import Strategy

class WorkingTestStrategy(Strategy):
    def init(self):
        self.sma = self.I(lambda: self.data.Close.rolling(20).mean())
    
    def next(self):
        if len(self.data) < 20:
            return
        
        if not self.position and self.data.Close[-1] > self.sma[-1]:
            self.buy()
        elif self.position and self.data.Close[-1] < self.sma[-1]:
            self.sell()
'''
    
    with open(test_strategies_dir / "working_test_strategy.py", 'w') as f:
        f.write(strategy_code)
    print(f"✅ Working strategy saved to: {test_strategies_dir / 'working_test_strategy.py'}")
    
    # Test Core Engine with isolated data
    print("🚀 Testing Core Engine with isolated data...")
    config = CoreEngineConfig()
    config.data_path = str(test_dir)
    config.strategies_path = str(test_strategies_dir)
    config.results_path = "C:/Users/andre/OneDrive/Desktop/Mastercode/Backtesting/TestResults"
    config.parallel_workers = 1  # Use single worker for testing
    config.verbose = True
    config.max_data_points = 100  # Use small dataset for testing
    
    engine = CoreEngine(config)
    
    try:
        print("🔄 Starting engine...")
        engine.run()
        print("✅ Core Engine completed successfully!")
        
        # Check if results were saved
        results_dir = Path(config.results_path)
        if results_dir.exists():
            result_folders = [f for f in results_dir.iterdir() if f.is_dir() and f.name.startswith('coreengine_')]
            if result_folders:
                latest_result = max(result_folders, key=lambda x: x.name)
                print(f"📁 Results saved to: {latest_result}")
                
                # List files in results directory
                print("📄 Result files:")
                for file in latest_result.rglob("*"):
                    if file.is_file():
                        print(f"   - {file.name}")
                        
                # Show sample results
                combined_file = latest_result / "combined_results.json"
                if combined_file.exists():
                    import json
                    with open(combined_file, 'r') as f:
                        results = json.load(f)
                    print(f"📊 Found {len(results)} result entries")
                    if results:
                        print("📈 Sample result:")
                        sample = results[0]
                        print(f"   - Strategy: {sample.get('strategy_name', 'N/A')}")
                        print(f"   - Data: {sample.get('data_file', 'N/A')}")
                        print(f"   - Return: {sample.get('Return [%]', 'N/A'):.2f}%")
                        print(f"   - Sharpe: {sample.get('Sharpe Ratio', 'N/A'):.2f}")
            else:
                print("⚠️ No result folders found")
        else:
            print("⚠️ Results directory not created")
            
    except Exception as e:
        print(f"❌ Error running Core Engine: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_engine_isolated()
