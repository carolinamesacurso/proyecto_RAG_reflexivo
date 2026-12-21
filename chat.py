
import asyncio

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from src.agente import root_agent

APP = "rag_reflexivo_workflow"
runner = Runner(app_name=APP, node=root_agent, session_service=InMemorySessionService())


def nombre_nodo(evento) -> str:
    ruta = evento.node_info.path or evento.author or "?"
    return ruta.split("/")[-1].split("@")[0]       # "rag_reflexivo/filtrar@1" → "filtrar"


async def preguntar(pregunta: str, detalle: bool = False):
    sesion = await runner.session_service.create_session(app_name=APP, user_id="alumno")
    entrada = types.Content(role="user", parts=[types.Part(text=pregunta)])

    print(f"❓ {pregunta}\n")
    async for evento in runner.run_async(user_id="alumno", session_id=sesion.id, new_message=entrada):
        texto = ""
        if evento.content and evento.content.parts:
            texto = "".join(p.text or "" for p in evento.content.parts if not p.thought).strip()
        if not texto:
            continue
        linea = texto if len(texto) < 200 else texto[:200] + "…"
        print(f"[{nombre_nodo(evento)}] {linea}")
        if detalle and evento.actions and evento.actions.state_delta:
            print(f"      Δ estado: {', '.join(evento.actions.state_delta)}")
    print("-" * 80)


# Bucle interactivo añadido para cumplir el requisito del enunciado.
async def main():
    while True:
        pregunta_usuario = input("Pregunta>>> ")

        if pregunta_usuario.lower() in ["salir", "exit", "quit"]:
            print("Chat terminado")
            break

        await preguntar(pregunta_usuario)


if __name__ == "__main__":
    asyncio.run(main())
