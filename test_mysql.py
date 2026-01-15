from flask_mysqldb import MySQL
from flask import Flask
from config import Config

app = Flask(__name__)
app.config['MYSQL_HOST'] = Config.MYSQL_HOST
app.config['MYSQL_PORT'] = Config.MYSQL_PORT
app.config['MYSQL_USER'] = Config.MYSQL_USER
app.config['MYSQL_PASSWORD'] = Config.MYSQL_PASSWORD
app.config['MYSQL_DB'] = Config.MYSQL_DB
app.config['MYSQL_CURSORCLASS'] = Config.MYSQL_CURSORCLASS

mysql = MySQL(app)

try:
    with app.app_context():
        cur = mysql.connection.cursor()
        cur.execute("SELECT DATABASE();")
        db = cur.fetchone()
        print("✅ Connected to database:", db)
except Exception as e:
    print("❌ Connection failed:", e)
