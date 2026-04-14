import mysql.connector
from mysql.connector import pooling
from typing import Optional
from contextlib import contextmanager
import os
from dotenv import load_dotenv

load_dotenv()


class DatabaseConfig:
    HOST: str = os.getenv("DB_HOST", "localhost")
    PORT: int = int(os.getenv("DB_PORT", "3306"))
    USER: str = os.getenv("DB_USER", "root")
    PASSWORD: str = os.getenv("DB_PASSWORD", "123456")
    DATABASE: str = os.getenv("DB_NAME", "chat_world")


class DatabaseConnection:
    _pool: Optional[pooling.MySQLConnectionPool] = None
    
    @classmethod
    def init_pool(cls, pool_size: int = 5):
        if cls._pool is None:
            cls._pool = pooling.MySQLConnectionPool(
                pool_name="chat_world_pool",
                pool_size=pool_size,
                host=DatabaseConfig.HOST,
                port=DatabaseConfig.PORT,
                user=DatabaseConfig.USER,
                password=DatabaseConfig.PASSWORD,
                database=DatabaseConfig.DATABASE,
                charset='utf8mb4',
                collation='utf8mb4_unicode_ci'
            )
    
    @classmethod
    def get_connection(cls):
        if cls._pool is None:
            cls.init_pool()
        return cls._pool.get_connection()
    
    @classmethod
    def close_pool(cls):
        if cls._pool:
            cls._pool = None


def get_cursor(dictionary: bool = True):
    conn = DatabaseConnection.get_connection()
    cursor = conn.cursor(dictionary=dictionary)
    return conn, cursor


def execute_query(sql: str, params: tuple = None, fetch: bool = True):
    conn, cursor = get_cursor()
    try:
        cursor.execute(sql, params)
        if fetch:
            result = cursor.fetchall()
            return result
        conn.commit()
        return cursor.lastrowid
    finally:
        cursor.close()
        conn.close()


def execute_many(sql: str, params_list: list):
    conn, cursor = get_cursor()
    try:
        cursor.executemany(sql, params_list)
        conn.commit()
        return cursor.rowcount
    finally:
        cursor.close()
        conn.close()


@contextmanager
def transaction():
    conn = DatabaseConnection.get_connection()
    conn.autocommit = False
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
