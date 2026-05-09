#!/usr/bin/env python
"""
Run the complete Spam Detection Web Application
This script starts both the API and Web server (or just the web server if API is separate)
"""

import os
import sys
import subprocess
import time
import threading
import webbrowser


def run_api_server():
    """Run the Flask API server"""
    os.chdir(os.path.dirname(__file__))
    subprocess.run([sys.executable, '-c', 'from src.web_api import main; main()'])


def run_web_server():
    """Run the web application server"""
    os.chdir(os.path.dirname(__file__))
    subprocess.run([sys.executable, 'web_app/app.py'])


def main():
    print("=" * 60)
    print("SPAM DETECTION SYSTEM - WEB EDITION")
    print("=" * 60)

    # Check if model exists
    model_path = 'models/spam_model.pkl'
    if not os.path.exists(model_path):
        print("\n[WARNING] No trained model found!")
        print("Please train the model first:")
        print("  python src/train_model.py")
        response = input("\nDo you want to train the model now? (y/n): ").strip().lower()
        if response == 'y':
            subprocess.run([sys.executable, 'src/train_model.py'])
        else:
            print("\n[ERROR] Cannot start web application without a model!")
            sys.exit(1)

    print("\n[INFO] Starting Spam Detection Web Application...")
    print("\nOption 1: Run both API and Web together")
    print("Option 2: Run only Web (API must be running separately)")

    choice = input("\nChoose (1/2): ").strip()

    if choice == '1':
        # Run both servers in separate threads
        print("\n[INFO] Starting API server on port 5000...")
        api_thread = threading.Thread(target=run_api_server, daemon=True)
        api_thread.start()

        time.sleep(2)

        print("[INFO] Starting Web server on port 8080...")
        web_thread = threading.Thread(target=run_web_server, daemon=True)
        web_thread.start()

        time.sleep(2)
        webbrowser.open('http://localhost:8080')

        print("\n" + "=" * 60)
        print("SERVERS RUNNING:")
        print("  API:  http://localhost:5000")
        print("  Web:  http://localhost:8080")
        print("=" * 60)
        print("\nPress Ctrl+C to stop all servers")

        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n[INFO] Shutting down...")
            sys.exit(0)

    else:
        # Run only web server (assuming API is already running)
        print("\n[INFO] Starting Web server only...")
        print("Make sure API is running on http://localhost:5000")
        run_web_server()


if __name__ == "__main__":
    main()
