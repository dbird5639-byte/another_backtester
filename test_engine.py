#!/usr/bin/env python3
"""
Test Engine - Simple test to verify engines work and save results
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

def create_test_strategy():
    """Create a simple test strategy"""
    from backtesting import Strategy
    
    class TestStrategy(Strategy):
        def init(self):
            self.sma = self.I(lambda: self.data.Close.rolling(20).mean())
        
        def next(self):
            if len(self.data) < 20:
                return
            
            if not self.position and self.data.Close[-1] > self.sma[-1]:
                self.buy()
            elif self.position and self.data.Close[-1] < self.sma[-1]:
                self.sell()
    
    return TestStrategy

def test_engine():
    """Test the engine functionality"""
    print("🧪 Testing Engine Functionality...")
    
    # Create test data
    print("📊 Creating test data...")
    test_data = create_test_data()
    
    # Save test data
    data_dir = Path("C:/Users/andre/OneDrive/Desktop/Mastercode/Backtesting/Data")
    data_dir.mkdir(parents=True, exist_ok=True)
    test_data.to_csv(data_dir / "test_data.csv")
    print(f"✅ Test data saved to: {data_dir / 'test_data.csv'}")
    
    # Create test strategy
    print("🎯 Creating test strategy...")
    test_strategy = create_test_strategy()
    
    # Save test strategy
    strategies_dir = Path("C:/Users/andre/OneDrive/Desktop/Mastercode/Backtesting/Strategies")
    strategies_dir.mkdir(parents=True, exist_ok=True)
    
    strategy_code = '''#!/usr/bin/env python3
"""
Test Strategy - Simple moving average crossover
"""

import pandas as pd
import numpy as np
from backtesting import Strategy

class TestStrategy(Strategy):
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
    
    with open(strategies_dir / "test_strategy.py", 'w') as f:
        f.write(strategy_code)
    print(f"✅ Test strategy saved to: {strategies_dir / 'test_strategy.py'}")
    
    # Test Core Engine
    print("🚀 Testing Core Engine...")
    config = CoreEngineConfig()
    config.data_path = str(data_dir)
    config.strategies_path = str(strategies_dir)
    config.results_path = "C:/Users/andre/OneDrive/Desktop/Mastercode/Backtesting/Results"
    config.parallel_workers = 1  # Use single worker for testing
    config.verbose = True
    
    engine = CoreEngine(config)
    
    try:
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
            else:
                print("⚠️ No result folders found")
        else:
            print("⚠️ Results directory not created")
            
    except Exception as e:
        print(f"❌ Error running Core Engine: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_engine()
