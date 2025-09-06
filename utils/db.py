import pymysql
from pymysql.err import MySQLError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.ext.declarative import declarative_base
import pandas as pd
from urllib.parse import quote_plus
# import logging

# logging.basicConfig()
# logging.getLogger('sqlalchemy.engine').setLevel(logging.INFO)

# MySQL database configuration
db_config = {
    'host': 'localhost',
    'user': 'root',
    'password': '123456',
    'database': 'fairsyn',
    # 'charset': 'utf8mb4'
}

password_encoded = quote_plus(db_config['password'])

class Database:
    def __init__(self):
        self.connection = None

    def connect(self):
        """connect to the MySQL database server"""
        try:
            self.connection = pymysql.connect(**db_config)
            # print("Connection to MySQL DB successful")
        except MySQLError as e:
            print(f"An error occurred: \n {e}")
            raise

    def execute_write_query(self, query, params=None):
        with self.connection.cursor() as cursor:
            try:
                cursor.execute(query, params)
                self.connection.commit()
                # print("Query executed successfully")
            except MySQLError as e:
                self.connection.rollback()
                raise

    def execute_read_query(self, query, params=None):
        with self.connection.cursor() as cursor:
            try:
                cursor.execute(query, params)
                result = cursor.fetchall()
                return result
            except MySQLError as e:
                print(f"An error occurred: \n {e}")
                raise

    def execute_read_query_to_df(self, query, params=None):
        try:
            df = pd.read_sql_query(query, self.connection, params=params)
            return df
        except MySQLError as e:
            print(f"An error occurred: \n {e}")
            raise

    def close(self):
        """close the connection to the MySQL database server"""
        if self.connection:
            self.connection.close()
            # print("Connection closed")

    def df_to_db(self, df, table_name):
        """Write a DataFrame to a MySQL database table"""
        Base = declarative_base()
        # create engine
        engine_str = f"mysql+pymysql://{db_config['user']}:{password_encoded}@{db_config['host']}/{db_config['database']}"
        engine = create_engine(engine_str)

        Session = sessionmaker(bind=engine)
        session = Session()

        try:
            df.to_sql(table_name, con=engine, if_exists='append', index=False)
            session.commit()
            
        except Exception as e:
            session.rollback()
            print(f"An error occurred: \n {e}")
            raise
            
        finally:
            session.close()

def get_db_connection():
    """Return a connection to the MySQL database server"""
    db = Database()
    db.connect()
    return db