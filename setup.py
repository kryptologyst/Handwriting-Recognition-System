#!/usr/bin/env python3
"""
Setup script for Handwriting Recognition System
"""

import os
import sys
import subprocess
import platform

def create_directories():
    """Create necessary directories."""
    directories = [
        'models',
        'data',
        'static',
        'static/css',
        'static/js',
        'templates',
        'tests'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✅ Created directory: {directory}")

def install_requirements():
    """Install required packages."""
    print("📦 Installing requirements...")
    try:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'])
        print("✅ Requirements installed successfully")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing requirements: {e}")
        return False
    return True

def check_python_version():
    """Check if Python version is compatible."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"❌ Python 3.8+ required. Current version: {version.major}.{version.minor}")
        return False
    print(f"✅ Python version {version.major}.{version.minor}.{version.micro} is compatible")
    return True

def check_system_requirements():
    """Check system requirements."""
    print("🔍 Checking system requirements...")
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Check available memory (approximate)
    try:
        import psutil
        memory_gb = psutil.virtual_memory().total / (1024**3)
        if memory_gb < 4:
            print(f"⚠️  Warning: Low memory ({memory_gb:.1f}GB). 4GB+ recommended.")
        else:
            print(f"✅ Available memory: {memory_gb:.1f}GB")
    except ImportError:
        print("ℹ️  psutil not available, skipping memory check")
    
    # Check platform
    system = platform.system()
    print(f"✅ Platform: {system} {platform.release()}")
    
    return True

def run_tests():
    """Run the test suite."""
    print("🧪 Running tests...")
    try:
        result = subprocess.run([sys.executable, '-m', 'pytest', 'tests/', '-v'], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            print("✅ All tests passed!")
            return True
        else:
            print(f"❌ Tests failed:\n{result.stdout}\n{result.stderr}")
            return False
    except FileNotFoundError:
        print("⚠️  pytest not found, skipping tests")
        return True

def main():
    """Main setup function."""
    print("🚀 Setting up Handwriting Recognition System")
    print("=" * 50)
    
    # Check system requirements
    if not check_system_requirements():
        print("❌ System requirements not met. Please check the requirements.")
        sys.exit(1)
    
    # Create directories
    create_directories()
    
    # Install requirements
    if not install_requirements():
        print("❌ Setup failed during requirements installation.")
        sys.exit(1)
    
    # Run tests
    if not run_tests():
        print("⚠️  Some tests failed, but setup can continue.")
    
    print("\n" + "=" * 50)
    print("🎉 Setup completed successfully!")
    print("\n📋 Next steps:")
    print("1. Run the web application: python app.py")
    print("2. Open your browser to: http://localhost:5000")
    print("3. Or run the command-line version: python handwriting_recognition.py")
    print("\n📚 For more information, see README.md")

if __name__ == "__main__":
    main()
