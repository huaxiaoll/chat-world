import uuid
from typing import List, Optional
from db.connection import execute_query, execute_many, transaction
from storage.base import StorageBackend, Message, SessionInfo, CharacterInfo


class  MySQLStorage(StorageBackend):
    def list_sessions(self) -> List[SessionInfo]:
        sql = """
            SELECT s.session_id, s.name, s.created_at, s.updated_at,
                   sc.character_id, c.name as character_name,
                   (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.session_id) as message_count
            FROM sessions s
            LEFT JOIN session_characters sc ON s.session_id = sc.session_id
            LEFT JOIN characters c ON sc.character_id = c.id
            ORDER BY s.updated_at DESC
        """
        rows = execute_query(sql)
        return [
            SessionInfo(
                session_id=row['session_id'],
                name=row['name'],
                character_name=row['character_name'] or '未知',
                created_at=row['created_at'].isoformat() if row['created_at'] else '',
                updated_at=row['updated_at'].isoformat() if row['updated_at'] else '',
                message_count=row['message_count'] or 0,
                character_id=row['character_id']
            )
            for row in rows
        ]

    def create_session(self, name: str, character_id: int) -> str:
        session_id = f"sess_{uuid.uuid4().hex[:12]}"
        
        sql_session = """
            INSERT INTO sessions (session_id, name)
            VALUES (%s, %s)
        """
        execute_query(sql_session, (session_id, name), fetch=False)
        
        sql_link = """
            INSERT INTO session_characters (session_id, character_id)
            VALUES (%s, %s)
        """
        execute_query(sql_link, (session_id, character_id), fetch=False)
        
        return session_id

    def get_session_info(self, session_id: str) -> Optional[SessionInfo]:
        sql = """
            SELECT s.session_id, s.name, s.created_at, s.updated_at,
                   sc.character_id, c.name as character_name,
                   (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.session_id) as message_count
            FROM sessions s
            LEFT JOIN session_characters sc ON s.session_id = sc.session_id
            LEFT JOIN characters c ON sc.character_id = c.id
            WHERE s.session_id = %s
        """
        rows = execute_query(sql, (session_id,))
        if not rows:
            return None
        row = rows[0]
        return SessionInfo(
            session_id=row['session_id'],
            name=row['name'],
            character_name=row['character_name'] or '未知',
            created_at=row['created_at'].isoformat() if row['created_at'] else '',
            updated_at=row['updated_at'].isoformat() if row['updated_at'] else '',
            message_count=row['message_count'] or 0,
            character_id=row['character_id']
        )

    def delete_session(self, session_id: str) -> bool:
        sql = "DELETE FROM sessions WHERE session_id = %s"
        execute_query(sql, (session_id,), fetch=False)
        return True

    def save_messages(self, session_id: str, messages: List[Message]) -> None:
        with transaction() as conn:
            cursor = conn.cursor()
            
            cursor.execute("DELETE FROM messages WHERE session_id = %s", (session_id,))
            
            if messages:
                sql_insert = """
                    INSERT INTO messages (session_id, role, character_id, character_name, content, timestamp)
                    VALUES (%s, %s, %s, %s, %s, %s)
                """
                params_list = [
                    (
                        session_id,
                        m.role,
                        m.character_id,
                        m.character_name,
                        m.content,
                        m.timestamp
                    )
                    for m in messages
                ]
                cursor.executemany(sql_insert, params_list)
            
            cursor.execute("UPDATE sessions SET updated_at = NOW() WHERE session_id = %s", (session_id,))
            cursor.close()

    def load_messages(self, session_id: str) -> List[Message]:
        sql = """
            SELECT role, character_id, character_name, content, timestamp
            FROM messages
            WHERE session_id = %s
            ORDER BY timestamp ASC
        """
        rows = execute_query(sql, (session_id,))
        return [
            Message(
                role=row['role'],
                content=row['content'],
                timestamp=row['timestamp'].isoformat() if row['timestamp'] else '',
                character_id=row['character_id'],
                character_name=row['character_name']
            )
            for row in rows
        ]

    def update_session_name(self, session_id: str, name: str) -> bool:
        sql = "UPDATE sessions SET name = %s WHERE session_id = %s"
        execute_query(sql, (name, session_id), fetch=False)
        return True

    def get_default_character(self) -> Optional[CharacterInfo]:
        sql = """
            SELECT id, name, description, personality, background, greeting, is_default
            FROM characters
            WHERE is_default = 1
            LIMIT 1
        """
        rows = execute_query(sql)
        if not rows:
            return None
        row = rows[0]
        return CharacterInfo(
            id=row['id'],
            name=row['name'],
            description=row['description'] or '',
            personality=row['personality'] or '',
            background=row['background'] or '',
            greeting=row['greeting'] or '',
            is_default=bool(row['is_default'])
        )

    def get_character_by_id(self, character_id: int) -> Optional[CharacterInfo]:
        sql = """
            SELECT id, name, description, personality, background, greeting, is_default
            FROM characters
            WHERE id = %s
        """
        rows = execute_query(sql, (character_id,))
        if not rows:
            return None
        row = rows[0]
        return CharacterInfo(
            id=row['id'],
            name=row['name'],
            description=row['description'] or '',
            personality=row['personality'] or '',
            background=row['background'] or '',
            greeting=row['greeting'] or '',
            is_default=bool(row['is_default'])
        )

    def get_character_by_name(self, name: str) -> Optional[CharacterInfo]:
        sql = """
            SELECT id, name, description, personality, background, greeting, is_default
            FROM characters
            WHERE name = %s
        """
        rows = execute_query(sql, (name,))
        if not rows:
            return None
        row = rows[0]
        return CharacterInfo(
            id=row['id'],
            name=row['name'],
            description=row['description'] or '',
            personality=row['personality'] or '',
            background=row['background'] or '',
            greeting=row['greeting'] or '',
            is_default=bool(row['is_default'])
        )

    def create_character(
        self,
        name: str,
        description: str,
        personality: str,
        background: str,
        greeting: str,
        is_default: bool
    ) -> CharacterInfo:
        if is_default:
            sql_clear_default = "UPDATE characters SET is_default = 0"
            execute_query(sql_clear_default, fetch=False)
        
        sql = """
            INSERT INTO characters (name, description, personality, background, greeting, is_default)
            VALUES (%s, %s, %s, %s, %s, %s)
        """
        execute_query(sql, (name, description, personality, background, greeting, is_default), fetch=False)
        
        sql_get = "SELECT id, name, description, personality, background, greeting, is_default FROM characters WHERE name = %s"
        rows = execute_query(sql_get, (name,))
        row = rows[0]
        return CharacterInfo(
            id=row['id'],
            name=row['name'],
            description=row['description'] or '',
            personality=row['personality'] or '',
            background=row['background'] or '',
            greeting=row['greeting'] or '',
            is_default=bool(row['is_default'])
        )

    def update_character(
        self,
        character_id: int,
        name: Optional[str] = None,
        description: Optional[str] = None,
        personality: Optional[str] = None,
        background: Optional[str] = None,
        greeting: Optional[str] = None,
        is_default: Optional[bool] = None
    ) -> CharacterInfo:
        updates = []
        params = []
        
        if name is not None:
            updates.append("name = %s")
            params.append(name)
        if description is not None:
            updates.append("description = %s")
            params.append(description)
        if personality is not None:
            updates.append("personality = %s")
            params.append(personality)
        if background is not None:
            updates.append("background = %s")
            params.append(background)
        if greeting is not None:
            updates.append("greeting = %s")
            params.append(greeting)
        if is_default is not None:
            if is_default:
                sql_clear_default = "UPDATE characters SET is_default = 0"
                execute_query(sql_clear_default, fetch=False)
            updates.append("is_default = %s")
            params.append(is_default)
        
        if updates:
            params.append(character_id)
            sql = f"UPDATE characters SET {', '.join(updates)} WHERE id = %s"
            execute_query(sql, tuple(params), fetch=False)
        
        return self.get_character_by_id(character_id)

    def list_characters(self) -> List[CharacterInfo]:
        sql = """
            SELECT id, name, description, personality, background, greeting, is_default
            FROM characters
            ORDER BY is_default DESC, name ASC
        """
        rows = execute_query(sql)
        return [
            CharacterInfo(
                id=row['id'],
                name=row['name'],
                description=row['description'] or '',
                personality=row['personality'] or '',
                background=row['background'] or '',
                greeting=row['greeting'] or '',
                is_default=bool(row['is_default'])
            )
            for row in rows
        ]
