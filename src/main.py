from llm.client import LLMClient
from character.character import Character
from character.character_manager import CharacterManager
from chat.manager import ChatManager
from storage.mysql_storage import MySQLStorage
from storage.base import SessionInfo
from session.manager import SessionManager
from backup.json_backup import JSONBackup
from db.connection import DatabaseConnection
from agent.executor import ToolExecutor
from agent.react.engine import ReActEngine


def print_header():
    print("=" * 50)
    print("  Welcome to Chat World!")
    print("=" * 50)


def print_commands():
    print("\n命令说明:")
    print("  quit/exit  - 退出程序")
    print("  clear      - 清空当前会话")
    print("  sessions   - 查看所有会话")
    print("  switch     - 切换会话")
    print("  new        - 创建新会话")
    print("  delete     - 删除会话")
    print()


def select_session(
    session_manager: SessionManager,
    character_manager: CharacterManager
) -> tuple[str | None, bool, Character | None, int | None]:
    sessions = session_manager.list_sessions()
    default_character = character_manager.get_default_character()
    
    if not default_character:
        print("\n错误: 未找到默认角色，请检查数据库")
        return None, False, None, None
    
    if not sessions:
        print("\n暂无历史会话，将创建新会话...")
        session_id = session_manager.create_session(
            default_character.id,
            default_character.name
        )
        return session_id, True, default_character, default_character.id
    
    print("\n历史会话:")
    print("-" * 50)
    for i, s in enumerate(sessions, 1):
        print(f"  [{i}] {s.name}")
        print(f"      角色: {s.character_name} | 消息数: {s.message_count}")
        print(f"      更新: {s.updated_at[:19].replace('T', ' ')}")
    print("-" * 50)
    print(f"  [n] 创建新会话")
    print(f"  [q] 退出程序")
    
    while True:
        choice = input("\n请选择 [1-{} / n / q]: ".format(len(sessions))).strip().lower()
        
        if choice == 'q':
            return None, False, None, None
        elif choice == 'n':
            session_id = session_manager.create_session(
                default_character.id,
                default_character.name
            )
            return session_id, True, default_character, default_character.id
        elif choice.isdigit():
            idx = int(choice) - 1
            if 0 <= idx < len(sessions):
                session_id = sessions[idx].session_id
                if session_manager.select_session(session_id):
                    session_info = sessions[idx]
                    character = character_manager.get_character_by_id(session_info.character_id)
                    if character is None:
                        character = default_character
                    return session_id, False, character, session_info.character_id
                else:
                    print("会话选择失败，请重新输入")
            else:
                print("无效选择，请重新输入")
        else:
            print("无效输入，请重新输入")


def handle_sessions_command(session_manager: SessionManager):
    sessions = session_manager.list_sessions()
    if not sessions:
        print("\n暂无历史会话")
        return
    
    print("\n所有会话:")
    print("-" * 50)
    for i, s in enumerate(sessions, 1):
        current = " (当前)" if s.session_id == session_manager.current_session_id else ""
        print(f"  [{i}] {s.name}{current}")
        print(f"      角色: {s.character_name} | 消息数: {s.message_count}")
    print("-" * 50)


def handle_switch_command(
    session_manager: SessionManager,
    character_manager: CharacterManager
) -> tuple[str | None, bool, Character | None, int | None]:
    sessions = session_manager.list_sessions()
    
    if not sessions:
        print("\n暂无可切换的会话")
        return None, False, None, None
    
    handle_sessions_command(session_manager)
    print("  [n] 创建新会话")
    
    while True:
        choice = input("\n请选择要切换的会话 [1-{} / n]: ".format(len(sessions))).strip().lower()
        
        if choice == 'n':
            default_character = character_manager.get_default_character()
            if default_character:
                session_id = session_manager.create_session(
                    default_character.id,
                    default_character.name
                )
                return session_id, True, default_character, default_character.id
            else:
                print("错误: 未找到默认角色")
                return None, False, None, None
        elif choice.isdigit():
            idx = int(choice) - 1
            if 0 <= idx < len(sessions):
                session_id = sessions[idx].session_id
                if session_manager.select_session(session_id):
                    session_info = sessions[idx]
                    character = character_manager.get_character_by_id(session_info.character_id)
                    if character is None:
                        character = character_manager.get_default_character()
                    return session_id, False, character, session_info.character_id
                else:
                    print("会话选择失败，请重新输入")
            else:
                print("无效选择")
        else:
            print("无效输入")


def handle_delete_command(
    session_manager: SessionManager,
    current_session_id: str,
    character_manager: CharacterManager
) -> tuple[str | None, bool, Character | None, int | None]:
    sessions = session_manager.list_sessions()
    if not sessions:
        print("\n暂无可删除的会话")
        return current_session_id, False, None, None
    
    handle_sessions_command(session_manager)
    
    choice = input("\n请输入要删除的会话序号 [1-{}]: ".format(len(sessions))).strip()
    if choice.isdigit():
        idx = int(choice) - 1
        if 0 <= idx < len(sessions):
            session_to_delete = sessions[idx]
            confirm = input(f"确认删除 '{session_to_delete.name}'? [y/N]: ").strip().lower()
            if confirm == 'y':
                is_current = session_to_delete.session_id == current_session_id
                session_manager.delete_session(session_to_delete.session_id)
                print(f"已删除会话: {session_to_delete.name}")
                
                if is_current:
                    print("\n当前会话已删除，请选择新会话...")
                    return select_session(session_manager, character_manager)
            else:
                print("已取消")
        else:
            print("无效选择")
    else:
        print("无效输入")
    
    return current_session_id, False, None, None


def init_chat_manager(
    storage: MySQLStorage,
    session_id: str,
    character: Character,
    character_id: int,
    enable_rerank: bool = True
) -> ChatManager:
    return ChatManager(
        character=character,
        character_id=character_id,
        storage=storage,
        session_id=session_id,
        enable_rerank=enable_rerank
    )


def init_agent(
    chat_manager: ChatManager,
    llm_client: LLMClient
) -> ReActEngine:
    """
    初始化Agent系统 - 创建工具注册中心、执行器和推理引擎
    
    作用：
        - 调用setup_tools()注册所有工具
        - 创建ToolExecutor负责工具执行
        - 创建ReActEngine负责推理循环
    
    Args:
        chat_manager: 聊天管理器实例
        llm_client: LLM客户端实例
    
    Returns:
        ReActEngine实例
    """
    registry = chat_manager.setup_tools()
    tool_executor = ToolExecutor(registry)
    tools = registry.to_openai_format()
    character_prompt = chat_manager.character.get_system_prompt()
    
    engine = ReActEngine(
        llm_client=llm_client,
        tool_executor=tool_executor,
        tools=tools,
        max_steps=5,
        character_prompt=character_prompt
    )
    
    return engine


def display_session_start(
    chat_manager: ChatManager,
    is_new: bool,
    session_manager: SessionManager
):
    session_info = session_manager.get_current_session_info()
    if session_info:
        print(f"\n当前会话: {session_info.name}")
    
    if is_new:
        greeting = chat_manager.start_conversation()
        print(f"\n🤖 {chat_manager.character.name}: {greeting}")
    else:
        print("\n加载历史对话:")
        print(chat_manager.get_history_display())


def backup_session(
    backup_service: JSONBackup,
    session_info: SessionInfo,
    chat_manager: ChatManager
):
    try:
        filepath = backup_service.backup_session(
            session_info=session_info,
            messages=chat_manager.get_all_messages(),
            character_name=chat_manager.character.name
        )
        print(f"已备份对话记录到: {filepath}")
    except Exception as e:
        print(f"备份失败: {e}")


def run():
    print_header()
    
    try:
        DatabaseConnection.init_pool()
    except Exception as e:
        print(f"\n数据库连接失败: {e}")
        print("请确保 MySQL 已启动，并且已执行 init.sql 初始化脚本")
        return
    
    storage = MySQLStorage()
    session_manager = SessionManager(storage)
    character_manager = CharacterManager(storage)
    llm_client = LLMClient()
    backup_service = JSONBackup()
    
    result = select_session(session_manager, character_manager)
    session_id, is_new, character, character_id = result
    
    if session_id is None:
        print("\n再见！")
        return
    
    chat_manager = init_chat_manager(storage, session_id, character, character_id)
    react_engine = init_agent(chat_manager, llm_client)
    display_session_start(chat_manager, is_new, session_manager)
    print_commands()
    
    while True:
        try:
            user_input = input("\n👤 你: ").strip()
        except (EOFError, KeyboardInterrupt):
            session_info = session_manager.get_current_session_info()
            if session_info:
                backup_session(backup_service, session_info, chat_manager)
            print("\n\n再见！")
            break
        
        if not user_input:
            continue
        
        cmd = user_input.lower()
        
        if cmd in ["quit", "exit"]:
            session_info = session_manager.get_current_session_info()
            if session_info:
                backup_session(backup_service, session_info, chat_manager)
            print("\n再见！")
            break
        
        if cmd == "clear":
            greeting = chat_manager.start_conversation()
            print(f"\n对话已清空！")
            print(f"🤖 {chat_manager.character.name}: {greeting}")
            continue
        
        if cmd == "sessions":
            handle_sessions_command(session_manager)
            continue
        
        if cmd == "switch":
            session_info = session_manager.get_current_session_info()
            if session_info:
                backup_session(backup_service, session_info, chat_manager)
            
            result = handle_switch_command(session_manager, character_manager)
            new_session_id, is_new, new_character, new_character_id = result
            if new_session_id:
                session_id = new_session_id
                character = new_character
                character_id = new_character_id
                chat_manager = init_chat_manager(storage, session_id, character, character_id)
                react_engine = init_agent(chat_manager, llm_client)
                display_session_start(chat_manager, is_new, session_manager)
            else:
                print("\n切换取消")
            continue
        
        if cmd == "new":
            default_character = character_manager.get_default_character()
            if default_character:
                session_id = session_manager.create_session(
                    default_character.id,
                    default_character.name
                )
                character = default_character
                character_id = default_character.id
                chat_manager = init_chat_manager(storage, session_id, character, character_id)
                react_engine = init_agent(chat_manager, llm_client)
                display_session_start(chat_manager, True, session_manager)
            else:
                print("错误: 未找到默认角色")
            continue
        
        if cmd == "delete":
            result = handle_delete_command(session_manager, session_id, character_manager)
            new_session_id, is_new, new_character, new_character_id = result
            if new_session_id != session_id:
                session_id = new_session_id
                if session_id is None:
                    print("\n再见！")
                    return
                character = new_character
                character_id = new_character_id
                chat_manager = init_chat_manager(storage, session_id, character, character_id)
                react_engine = init_agent(chat_manager, llm_client)
                display_session_start(chat_manager, True, session_manager)
            continue
        
        chat_manager.add_user_message(user_input)
        
        print(f"\n🤖 {chat_manager.character.name}: ", end="", flush=True)
        
        context = chat_manager.get_messages_for_api(include_relevant=False)
        history = [msg for msg in context if msg["role"] != "system"]
        
        full_response = react_engine.run(user_input, context=history)
        print(full_response)
        
        chat_manager.add_assistant_message(full_response)


if __name__ == "__main__":
    run()
