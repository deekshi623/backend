-- SQL Schema for motion_bite (motion_artifact database)

CREATE DATABASE IF NOT EXISTS motion_artifact;
USE motion_artifact;

-- Table structure for table `users`
CREATE TABLE IF NOT EXISTS users (
    id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    email VARCHAR(255) NOT NULL UNIQUE,
    password VARCHAR(255) NOT NULL,
    profile_photo VARCHAR(255),
    otp VARCHAR(6),
    otp_created_at TIMESTAMP NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Table structure for table `signals`
CREATE TABLE IF NOT EXISTS signals (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NOT NULL,
    signal_type VARCHAR(50),
    signal_data LONGTEXT,
    sampling_rate INT,
    duration FLOAT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

-- Table structure for table `ai_results`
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
);
