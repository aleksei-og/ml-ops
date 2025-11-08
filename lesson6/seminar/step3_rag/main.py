import base64
import os
from datetime import datetime
from src.rag_system import create_rag_system


def save_animation(animation_data: dict, query: str):
    """Сохранение анимации в файл"""
    if not animation_data.get("success") or not animation_data.get("animation"):
        print(" No animation data to save")
        return None

    # Создаем папку для результатов если её нет
    os.makedirs("results", exist_ok=True)

    # Генерируем имя файла
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_query = "".join(c for c in query if c.isalnum() or c in (' ', '-', '_')).rstrip()
    safe_query = safe_query.replace(' ', '_')[:50]

    filename = f"results/{timestamp}_{safe_query}.gif"

    try:
        # Декодируем и сохраняем GIF
        gif_data = base64.b64decode(animation_data["animation"])
        with open(filename, "wb") as f:
            f.write(gif_data)

        print(f" Animation saved: {filename}")
        print(f" Frames: {animation_data.get('frames', 'N/A')}")
        return filename

    except Exception as e:
        print(f" Error saving animation: {e}")
        return None


def main():
    """Главная функция для тестирования RAG системы"""
    print(" RAG Animation System")
    print("=" * 40)

    try:
        # Создаем RAG систему
        rag_system = create_rag_system()
        print(" RAG system initialized")

        # Проверяем базу данных поз
        if not rag_system.poses_database:
            print(" No poses found in database")
            return

        print(f" Loaded {len(rag_system.poses_database)} poses from database")

        # Тестовые запросы
        test_queries = [
            "танец макарена",
            "прыжок",
            "приветствие",
            "танец"
        ]

        for query in test_queries:
            print(f"\n Processing: '{query}'")
            print("-" * 30)

            # Создаем анимацию
            result = rag_system.create_animation_from_query(query)

            if "error" in result:
                print(f" Error: {result['error']}")
            else:
                print(f" Animation created successfully!")
                print(f" Frames: {result.get('frames', 'N/A')}")

                # Сохраняем анимацию
                filename = save_animation(result, query)
                if filename:
                    print(f" Saved to: {filename}")

            print("-" * 30)

    except Exception as e:
        print(f" System error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()