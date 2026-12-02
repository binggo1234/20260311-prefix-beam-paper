#include "svc_ablation_policy.hpp"
#define GRADUATE_NATIVE_PARAMETER_HOOK(parameters) graduate_svc_ablation::configure_root(parameters)
#define GRADUATE_NATIVE_RESULT_HOOK(result) graduate_svc_ablation::decorate(result)
#define GRADUATE_TRACE_ENTRY_NAME native_trace_main
#include "../svc_board_trace_20261201/trace_rectangle.cpp"

int main(int argc, char** argv)
{
    try {
        if (argc != 5 && argc != 6)
            throw std::invalid_argument("usage: svc_native_ablation instance.json new_prefix seconds ON|OFF [BASE|OUTER_OFF|GUIDE4|GUIDE5|OUTER_OFF_GUIDE5|OUTER_OFF_GUIDE5_INNER_OFF]");
        graduate_svc_ablation::select(argc == 6? argv[5]: "BASE");
        graduate_svc_trace::state().enrich_json = graduate_svc_ablation::decorate;
        return native_trace_main(5, argv);
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
