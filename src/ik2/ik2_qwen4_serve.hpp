// EL CAMINO --serve DE LA RUTA QWEN4.
//
// El motor habla con serve/server.py por lineas de texto: el servidor escribe una peticion en stdin y el
// motor responde en stdout.  Este header es la parte que NO necesita la GPU - el formato de la linea y
// el reparto del prefijo entre conversaciones - para que se pueda probar en el host.
//
// EL FORMATO (lo que escribe serve/server.py):
//
//     GEN <max_new> [clave=valor ...] <id,id,id,...>
//
// La lista de ids va al final, separada por comas.  Las claves que el servidor manda y que el motor no
// conoce (think_budget, los knobs del afinador) se ignoran: el motor no tiene que entenderlas para
// atender la peticion.
//
// LA RESPUESTA (lo que el motor escribe):
//
//     T <id>                       un token
//     PP <leidos> <total> <ms> <tok_s> <reuso>   el progreso del prompt (por trozo)
//     DONE <generados> <prompt_tokens> <prompt_ms> <decode_ms> <motivo> <aceptados> <ofrecidos> <reuso>
//     ERR <mensaje>
//
// EL ORDEN DE LOS CAMPOS DEL PP LO FIJA EL SERVIDOR: lee leidos y total, y despues ms y tokens/s; el
// reuso va AL FINAL.  En el DONE, los tres campos del final son los del panel del servidor: el drafter
// (aqui no hay, asi que ceros) y cuantos tokens traia ya la cache de conversaciones.
//
// Y al arrancar, antes de leer la primera peticion:
//
//     READY <contexto> [stop]
//
// LA CACHE DE CONVERSACIONES.
//
// Una peticion suele empezar por los mismos tokens que la anterior: el bucle de un agente, la conversa
// que crece.  Si el motor guarda el estado de la ultima peticion, la siguiente solo tiene que prefillar
// lo que no coincide.  Eso es lo que hace la cache de conversaciones: guarda los tokens de cada prompt y
// la posicion en la que esta la instantanea del estado.
//
// LA REUTILIZACION.  Con `common` = el prefijo comun mas largo entre la peticion y el historial de la
// ranura, el estado guardado sirve solo si la instantanea esta en una posicion que no pase de `common`:
// ahi el estado es valido (es el de una posicion del prompt, con los mismos tokens delante) y el prompt
// se vuelve a prefillar desde ahi.  Si la instantanea esta mas adelante, el estado ya no describe la
// posicion `common` - el prefijo cambio - y no se puede usar: la peticion empieza de cero.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ik2::qwen4 {

/// Los knobs de una peticion: los que el servidor manda por linea.
struct ServeParams {
    int max_new = 64;
    double temperature = 0.8;
    double top_p = 0.95;
    double min_p = 0.0;
    int top_k = 40;
    long long seed = -1;  ///< < 0 = sin semilla (el reloj)
};

/// Una peticion del protocolo.
struct ServeRequest {
    ServeParams p;
    std::vector<int> ids;
};

/// Parsea una linea "GEN ...".  Devuelve false si la linea no es una peticion (el `err` dice por que).
/// Las claves que no se conocen se ignoran; las que se conocen pero estan mal son un error: un
/// `temperature=abc` es mejor un error que un 0.8 en silencio.
bool parse_serve_gen(const std::string& line, ServeRequest& out, std::string& err);

/// LAS LINEAS DE RESPUESTA, en el orden de campos que las lee serve/server.py.  Estan aqui y no en
/// el bucle (ik2_qwen4_serve.cu) porque son aritmetica de protocolo, no memoria: un campo fuera de
/// sitio no da un fallo visible, da un numero mal en el panel del servidor, y eso lo puede comprobar
/// un test de host sin GPU.
///
/// El PP: los tokens ya leidos, los del trozo entero, los milisegundos del prompt, los tokens/s y los
/// tokens que la cache de conversaciones ya tenia.  El servidor lee leidos y total, luego ms y tokens/s,
/// y el reuso AL FINAL.
std::string serve_pp_line(int64_t done, int64_t total, double ms, double tok_s, int64_t reused);

/// El DONE: los tokens generados, los del prompt, los milisegundos de cada uno, el motivo y los tres
/// del panel del servidor: los aceptados y los ofrecidos del drafter (ceros: en el camino --serve no
/// hay drafter) y los tokens del prompt que traia ya la cache.
std::string serve_done_line(int generated, size_t prompt_tokens, double prompt_ms, double decode_ms,
                            const char* reason, int64_t reused);

/// LA CACHE DE CONVERSACIONES: los prompts de las peticiones anteriores y donde esta el estado.
class ConvCache {
public:
    /// Una conversacion guardada.
    struct Slot {
        std::vector<int> hist;   ///< los tokens del prompt
        int64_t snap_pos = -1;   ///< la posicion de la instantanea del estado (-1 = no hay)
    };

    /// El resultado de buscar el prefijo comun.
    struct Match {
        int slot = -1;      ///< la ranura que lo tiene (-1 = ninguna)
        int64_t common = 0;  ///< cuantos tokens coinciden
    };

    void set_slots(int n);
    int slots() const { return (int) m_slots.size(); }

    /// La ranura cuyo historial comparte el prefijo mas largo con `ids`.
    Match match(const std::vector<int>& ids) const;

    /// Desde que posicion hay que prefillar: la de la instantanea si no pasa de `common`, o -1 (de cero).
    int64_t reuse_from(int slot, int64_t common) const;

    /// La peticion `ids` pasa a ser el historial de la ranura (su instantanea esta en su final).
    void commit(int slot, const std::vector<int>& ids);

    /// Donde esta la instantanea de la ranura.
    int64_t snap_pos(int slot) const;
    /// El historial de la ranura.
    const std::vector<int>& hist(int slot) const;

private:
    std::vector<Slot> m_slots;
};

}  // namespace ik2::qwen4
