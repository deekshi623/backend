import mysql.connector
import os

def init_db():
    config = {
        'host': 'localhost',
        'user': 'root',
        'password': '',
        'database': 'motion_artifact'
    }

    try:
        # Connect to MySQL (without database first to create it)
        conn = mysql.connector.connect(
            host=config['host'],
            user=config['user'],
            password=config['password']
        )
        cursor = conn.cursor()
        
        # Create database
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS {config['database']}")
        print(f"Database '{config['database']}' ensured.")
        
        cursor.close()
        conn.close()

        # Connect to the specific database
        conn = mysql.connector.connect(**config)
        cursor = conn.cursor()

        # Create users table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INT AUTO_INCREMENT PRIMARY KEY,
                name VARCHAR(255) NOT NULL,
                email VARCHAR(255) NOT NULL UNIQUE,
                password VARCHAR(255) NOT NULL,
                photo VARCHAR(255),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        print("Table 'users' ensured.")

        # Create ai_results table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS ai_results (
                id INT AUTO_INCREMENT PRIMARY KEY,
                user_id INT NOT NULL,
                signal_type VARCHAR(50),
                heart_rate INT,
                noise_level FLOAT,
                snr FLOAT,
                signal_quality FLOAT,
                baseline_stability FLOAT,
                artifact_reduction FLOAT,
                confidence FLOAT,
                bp_systolic INT,
                bp_diastolic INT,
                file_path VARCHAR(255),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
        """)
        print("Table 'ai_results' ensured.")

        # Create signals table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS signals (
                id INT AUTO_INCREMENT PRIMARY KEY,
                user_id INT NOT NULL,
                signal_type VARCHAR(50),
                signal_data LONGTEXT,
                sampling_rate INT,
                duration FLOAT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
        """)
        print("Table 'signals' ensured.")

        conn.commit()
        cursor.close()
        conn.close()
        print("Database initialization complete!")

    except Exception as e:
        print(f"Error initializing database: {e}")

if __name__ == "__main__":
    init_db()
