# Publish one mtl5_bench platform session (#721, #737, #758).
#
#   cmake -DRESULTS=<results dir> -DMACHINE=<systems.md name> -P benchmarks/publish_platform.cmake
#
# RESULTS is the directory platform.sh / platform.ps1 wrote (by default
# build-platform/results/<host>-<UTC time>); MACHINE is the machine's name in
# docs/benchmarks/systems.md, lower case (i7-12700k, ryzen-9-8945hs, ...).
#
# What it does, checking before it writes anything:
#   1. Validates the session: every <variant>-t<T>.json is schema mtl5-bench/1
#      and has its .json.sysinfo sidecar and its .md card; summary.md exists;
#      every run is the same commit and class; no run has a failed check and
#      none was built from a dirty tree (a FAIL blocks a card, #737).
#   2. Copies the session -- JSON, sidecars, cards, summary.md and the
#      preflight records -- to benchmarks/data/<MACHINE>/mtl5_bench/<session>/,
#      where <session> is YYYYMMDDTHHMMSSZ: the UTC start in the results
#      directory's default name, else summary.md's finish time. The data
#      directory is append-only: a session already there is left alone if its
#      files are identical, and refused if they differ. Every session ever
#      published stays, which is what stillwater-sc/mtl5-python#121 ingests.
#   3. Writes docs/benchmarks/cards/<MACHINE>.md, the machine's card page
#      (cards/<MACHINE>-<class>.md for a class other than medium, the standard
#      card, #885):
#      a provenance table (session, commit, class, runs, CPUs, clock policy,
#      the raw data, earlier sessions); "Across the runs", each area's median
#      %roof and each entry's median time per run, the fastest in bold (#799);
#      then the session's cards, each run's entry table folded into a
#      <details> block. The page shows
#      the LATEST published session; publishing an older one leaves it alone.
#      Table cells are repaired if the cards came from an mtl5_bench that did
#      not escape `|` (before #758).
#   4. Registers the page in docs-site/sync-content.mjs's FILE_MAP if it is
#      not there.
#   5. Sets the machine's "mtl5_bench card" cell in systems.md's Systems table
#      to [Card](cards/<MACHINE>.md), marked (preliminary) if the page is.
#      Only with the page: publishing an older session leaves both alone.
#
# Options (-D before -P):
#   PRELIMINARY=ON     mark the page preliminary: measured outside #737's
#                      methodology (unpinned cores, clock policy, one session).
#   NOTE="text"        a sentence for the page, after the preliminary mark.
#   ALLOW_DIRTY=ON     accept runs built from a dirty tree (the page says so).
#   ALLOW_FAIL=ON      accept runs with failed checks (the page says so).
#   SESSION=<stamp>    the session name, if neither the directory name nor
#                      summary.md carries a time.
#   DRY_RUN=ON         validate and report what would be written; write nothing.
#   DATA_ONLY=ON       step 2 only: copy the session into benchmarks/data and
#                      leave the page, FILE_MAP and systems.md alone. For the
#                      wall-clock tracking sessions (#944, benchmarks/tracking/).
#                      Also writes data-only.txt into the session's directory,
#                      so that a later card does not count it (issue 1105).
#
# Then review and commit the data directory, the page, sync-content.mjs and
# systems.md; the script prints the paths.

cmake_minimum_required(VERSION 3.22)

get_filename_component(REPO "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)

function(fail msg)
    message(FATAL_ERROR "publish_platform: ${msg}")
endfunction()
function(note msg)
    message(STATUS "publish_platform: ${msg}")
endfunction()

# -- arguments -------------------------------------------------------------------
if(NOT DEFINED RESULTS OR NOT DEFINED MACHINE)
    fail("usage: cmake -DRESULTS=<results dir> -DMACHINE=<systems.md name> -P ${CMAKE_CURRENT_LIST_FILE}")
endif()
get_filename_component(RESULTS "${RESULTS}" ABSOLUTE)
if(NOT IS_DIRECTORY "${RESULTS}")
    fail("RESULTS is not a directory: ${RESULTS}")
endif()
if(NOT MACHINE MATCHES "^[a-z0-9][a-z0-9.-]*$")
    fail("MACHINE must be the systems.md name in lower case (letters, digits, '.', '-'): '${MACHINE}'")
endif()

set(SYSTEMS_MD "${REPO}/docs/benchmarks/systems.md")
file(READ "${SYSTEMS_MD}" systems_text)
string(TOLOWER "${systems_text}" systems_lower)
string(FIND "${systems_lower}" "`${MACHINE}`" at)
if(at EQUAL -1)
    fail("'${MACHINE}' is not a machine in docs/benchmarks/systems.md -- register it there first "
         "(the name in backticks in the Systems table)")
endif()

# -- 1. validate the session -----------------------------------------------------
file(GLOB jsons "${RESULTS}/*.json")
list(SORT jsons)
if(NOT jsons)
    fail("no <variant>-t<T>.json in ${RESULTS} -- is this a platform.sh / platform.ps1 results directory?")
endif()
if(NOT EXISTS "${RESULTS}/summary.md")
    fail("${RESULTS}/summary.md is missing -- the session did not finish")
endif()

set(commit "")
set(class "")
set(dirty OFF)
set(total_failed 0)
set(runs "")
set(governor "")
set(cpus "")
set(bench_cpus "")      # the widest run's pin list (#737), when the session was pinned
set(competing "")
set(copy_list "${RESULTS}/summary.md")

foreach(json IN LISTS jsons)
    get_filename_component(name "${json}" NAME)
    string(REGEX REPLACE "\\.json$" "" base "${json}")
    foreach(need "${json}.sysinfo" "${base}.md")
        if(NOT EXISTS "${need}")
            fail("${name}: ${need} is missing -- every run needs its sidecar and its card")
        endif()
    endforeach()
    list(APPEND copy_list "${json}" "${json}.sysinfo" "${base}.md")

    file(READ "${json}" js)
    string(JSON schema ERROR_VARIABLE err GET "${js}" schema)
    if(err OR NOT schema STREQUAL "mtl5-bench/1")
        fail("${name}: not an mtl5-bench/1 result (schema '${schema}')")
    endif()
    string(JSON label GET "${js}" label)
    string(JSON run_class GET "${js}" class)
    string(JSON n LENGTH "${js}" results)
    set(failed 0)
    if(n GREATER 0)
        math(EXPR last "${n} - 1")
        foreach(i RANGE ${last})
            string(JSON ok GET "${js}" results ${i} check ok)
            string(JSON e ERROR_VARIABLE no_error GET "${js}" results ${i} error)
            if(NOT ok OR (NOT no_error AND NOT e STREQUAL ""))
                math(EXPR failed "${failed} + 1")
            endif()
        endforeach()
    endif()
    math(EXPR total_failed "${total_failed} + ${failed}")

    # The sidecar: key=value, the build's provenance plus preflight's state.
    file(STRINGS "${json}.sysinfo" lines)
    set(sc_commit "")
    set(sc_dirty "")
    set(sc_threads "")
    set(sc_pin "<not recorded>")      # this run's bench_cpus (#737)
    set(sc_policy "<not recorded>")   # this run's clock_policy (#737)
    foreach(line IN LISTS lines)
        if(line MATCHES "^git_commit=(.*)$")
            set(sc_commit "${CMAKE_MATCH_1}")
        elseif(line MATCHES "^git_dirty=(.*)$")
            set(sc_dirty "${CMAKE_MATCH_1}")
        elseif(line MATCHES "^pool_size=(.*)$")
            set(sc_threads "${CMAKE_MATCH_1}")
        elseif(line MATCHES "^governor=(.*)$" AND governor STREQUAL "")
            set(governor "${CMAKE_MATCH_1}")
        elseif(line MATCHES "^cpu_affinity=(.*)$" AND cpus STREQUAL "")
            set(cpus "${CMAKE_MATCH_1}")
        elseif(line MATCHES "^bench_cpus=(.*)$" AND sc_pin STREQUAL "<not recorded>")
            set(sc_pin "${CMAKE_MATCH_1}")
        elseif(line MATCHES "^clock_policy=(.*)$" AND sc_policy STREQUAL "<not recorded>")
            set(sc_policy "${CMAKE_MATCH_1}")
        elseif(line MATCHES "^competing_load=(.*)$" AND competing STREQUAL "")
            set(competing "${CMAKE_MATCH_1}")
        endif()
    endforeach()
    if(sc_commit STREQUAL "")
        fail("${name}.sysinfo has no git_commit -- not an mtl5_bench sidecar")
    endif()
    # One session is one pinning policy and one clock policy (#737): a run left
    # in a reused --out by an earlier, differently pinned session must not lend
    # this page its provenance.
    if(sc_pin MATCHES "^(unpinned|<not recorded>)$")
        set(sc_pin_kind "${sc_pin}")
    else()
        set(sc_pin_kind "pinned")
    endif()
    if(NOT DEFINED pin_kind)
        set(pin_kind "${sc_pin_kind}")
        set(clock_policy "${sc_policy}")
    elseif(NOT pin_kind STREQUAL sc_pin_kind OR NOT clock_policy STREQUAL sc_policy)
        fail("${name}: CPUs ${sc_pin}, clock policy '${sc_policy}', but an earlier run is ${pin_kind}, "
             "'${clock_policy}' -- one session is one pinning and one clock policy")
    endif()
    # The widest pin list: the run at the most threads names every CPU.
    string(LENGTH "${sc_pin}" new_len)
    string(LENGTH "${bench_cpus}" old_len)
    if(sc_pin_kind STREQUAL "pinned" AND new_len GREATER old_len)
        set(bench_cpus "${sc_pin}")
    endif()
    if(commit STREQUAL "")
        set(commit "${sc_commit}")
        set(class "${run_class}")
    elseif(NOT commit STREQUAL sc_commit OR NOT class STREQUAL run_class)
        fail("${name}: commit ${sc_commit}, class ${run_class}, but an earlier run is ${commit}, ${class} "
             "-- one session is one commit and one class")
    endif()
    if(sc_dirty STREQUAL "1")
        set(dirty ON)
    endif()
    if(sc_threads STREQUAL "1")
        set(t_word "thread")
    else()
        set(t_word "threads")
    endif()
    string(APPEND runs "${label} at ${sc_threads} ${t_word}, ")
    note("${name}: ${label}, ${sc_threads} ${t_word}, ${n} entries, ${failed} failed")
endforeach()
string(REGEX REPLACE ", $" "" runs "${runs}")

if(dirty AND NOT ALLOW_DIRTY)
    fail("the runs were built from a dirty tree (git_dirty=1), so the result cannot be reproduced. "
         "Re-run on a clean tree, or pass -DALLOW_DIRTY=ON and the page will say so.")
endif()
if(total_failed GREATER 0 AND NOT ALLOW_FAIL)
    fail("${total_failed} failed check(s): a FAIL blocks a card (#737) -- file it, fix it, re-run. "
         "-DALLOW_FAIL=ON publishes anyway and the page says so.")
endif()

foreach(rec preflight-before-build.txt preflight.txt)
    if(EXISTS "${RESULTS}/logs/${rec}")
        list(APPEND copy_list "${RESULTS}/logs/${rec}")
    endif()
endforeach()

# The session's name: when it started, from the results directory's default
# name (<host>-<UTC start>); else when it finished, from summary.md's last
# header line, which both platform scripts write at the end; else SESSION.
file(READ "${RESULTS}/summary.md" summary)
if(NOT DEFINED SESSION)
    get_filename_component(dirname "${RESULTS}" NAME)
    if(dirname MATCHES "([0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]T[0-9][0-9][0-9][0-9][0-9][0-9]Z)$")
        set(SESSION "${CMAKE_MATCH_1}")
    elseif(summary MATCHES "([0-9][0-9][0-9][0-9])-([0-9][0-9])-([0-9][0-9])T([0-9][0-9]):([0-9][0-9]):([0-9][0-9])Z")
        set(SESSION "${CMAKE_MATCH_1}${CMAKE_MATCH_2}${CMAKE_MATCH_3}T${CMAKE_MATCH_4}${CMAKE_MATCH_5}${CMAKE_MATCH_6}Z")
    else()
        fail("cannot tell when the session ran -- pass -DSESSION=YYYYMMDDTHHMMSSZ")
    endif()
endif()
# (CMake regexes have no {n} counts, so the digits are spelled out.)
if(NOT SESSION MATCHES "^[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]T[0-9][0-9][0-9][0-9][0-9][0-9]Z$")
    fail("SESSION must be YYYYMMDDTHHMMSSZ (UTC), got '${SESSION}'")
endif()

# A card session has a CPU run (issue 1105). A session of device runs alone
# (cuda, metal, hip or vulkan) is published with DATA_ONLY=ON, so that it never
# becomes the machine's latest card session.
set(has_cpu_run OFF)
foreach(src IN LISTS copy_list)
    get_filename_component(fn "${src}" NAME)
    if(fn MATCHES "^(native|native-fast|blas)-t[0-9]+\\.json\\.sysinfo$")
        set(has_cpu_run ON)
    endif()
endforeach()
if(NOT DATA_ONLY AND NOT has_cpu_run)
    fail("${RESULTS} has no CPU run (native, native-fast or blas), so it is not a card session: "
         "publish a device session with -DDATA_ONLY=ON")
endif()

# -- 2. copy to benchmarks/data, append-only -------------------------------------
set(DATA_REL "benchmarks/data/${MACHINE}/mtl5_bench/${SESSION}")
set(DATA "${REPO}/${DATA_REL}")
set(already OFF)
if(IS_DIRECTORY "${DATA}")
    foreach(src IN LISTS copy_list)
        get_filename_component(fn "${src}" NAME)
        if(NOT EXISTS "${DATA}/${fn}")
            fail("${DATA_REL} exists but has no ${fn} -- the data directory is append-only; "
                 "inspect it rather than overwrite it")
        endif()
        file(SHA256 "${src}" h_src)
        file(SHA256 "${DATA}/${fn}" h_dst)
        if(NOT h_src STREQUAL h_dst)
            fail("${DATA_REL}/${fn} differs from ${src} -- a published session is never overwritten. "
                 "If this is a different session, pass -DSESSION=<its own stamp>.")
        endif()
    endforeach()
    set(already ON)
    note("${DATA_REL} is already published with identical files")
elseif(NOT DRY_RUN)
    file(MAKE_DIRECTORY "${DATA}")
    foreach(src IN LISTS copy_list)
        get_filename_component(fn "${src}" NAME)
        file(COPY_FILE "${src}" "${DATA}/${fn}" ONLY_IF_DIFFERENT)
    endforeach()
    list(LENGTH copy_list n_files)
    note("copied ${n_files} files to ${DATA_REL}")
endif()

# DATA_ONLY: a tracking session (#944) adds to the data and nothing else. The
# card page stays on the paired sessions it was published from (#737), since one
# session has no repeatability band; benchmarks/tracking/ reports the session.
set(DATA_ONLY_MARKER "data-only.txt")
if(DATA_ONLY)
    if(already AND NOT EXISTS "${DATA}/${DATA_ONLY_MARKER}")
        # Published before, not DATA_ONLY: it may be a card session, which a
        # mark would hide from the next card publish. Left as it is.
        note("${DATA_REL} was published before without ${DATA_ONLY_MARKER}: not marked data-only")
    elseif(NOT DRY_RUN)
        file(WRITE "${DATA}/${DATA_ONLY_MARKER}"
             "Published with publish_platform.cmake -DDATA_ONLY=ON: data only, not a card session.\n")
    endif()
    if(NOT DRY_RUN)
        message(STATUS "publish_platform: done (DATA_ONLY: the card page, FILE_MAP and systems.md "
                       "are left alone). Review, then commit:\n  git add ${DATA_REL}")
    endif()
    return()
endif()
# Published as a card session now: a marker left by an earlier DATA_ONLY publish
# of this session would keep it out of the discovery below.
if(NOT DRY_RUN AND EXISTS "${DATA}/${DATA_ONLY_MARKER}")
    file(REMOVE "${DATA}/${DATA_ONLY_MARKER}")
    if(EXISTS "${DATA}/${DATA_ONLY_MARKER}")
        fail("cannot remove ${DATA_REL}/${DATA_ONLY_MARKER}: the next publish would not count this card session")
    endif()
    note("removed ${DATA_REL}/${DATA_ONLY_MARKER}: this session is now a card session")
endif()

# -- 3. the card page --------------------------------------------------------------
# One page per machine and class (#885). `medium` is the standard card,
# cards/<MACHINE>.md, the one the Systems table links; another class gets its own
# page, cards/<MACHINE>-<class>.md, so a large session never replaces the
# medium card. "Latest" and "earlier sessions" count this class's card sessions
# only (issue 1105): a session with a CPU run (native, native-fast or blas) that
# was not published DATA_ONLY. A device session (#1034: cuda, metal, hip or
# vulkan runs only) and a tracking session (#944, marked data-only.txt) are in
# the data, but are not what the card shows, so neither is "latest".
if(class STREQUAL "medium")
    set(CARD "${MACHINE}")
else()
    set(CARD "${MACHINE}-${class}")
endif()
set(PAGE_REL "docs/benchmarks/cards/${CARD}.md")
set(PAGE "${REPO}/${PAGE_REL}")

file(GLOB all_sessions LIST_DIRECTORIES true RELATIVE "${REPO}/benchmarks/data/${MACHINE}/mtl5_bench"
     "${REPO}/benchmarks/data/${MACHINE}/mtl5_bench/*")
set(sessions "${SESSION}")
foreach(s IN LISTS all_sessions)
    set(s_dir "${REPO}/benchmarks/data/${MACHINE}/mtl5_bench/${s}")
    if(EXISTS "${s_dir}/${DATA_ONLY_MARKER}")
        continue()
    endif()
    file(GLOB s_sidecars "${s_dir}/native-t*.json.sysinfo" "${s_dir}/native-fast-t*.json.sysinfo"
                         "${s_dir}/blas-t*.json.sysinfo")
    if(NOT s_sidecars)
        continue()
    endif()
    list(GET s_sidecars 0 s_sidecar)
    file(STRINGS "${s_sidecar}" s_class REGEX "^class=" LIMIT_COUNT 1)
    if(s_class STREQUAL "class=${class}")
        list(APPEND sessions "${s}")
    endif()
endforeach()
list(REMOVE_DUPLICATES sessions)
list(SORT sessions)
list(GET sessions -1 latest)

if(NOT SESSION STREQUAL latest)
    note("${SESSION} is older than the latest published ${class} session ${latest}: the page is left alone")
else()
    # Cards as one markdown body: summary.md without its H1 and its
    # "Class ..., variants ..." line (both are in the provenance table), and
    # with table cells repaired where an older mtl5_bench left `|` unescaped.
    # Line by line with string(FIND), never as a CMake list: card text may hold
    # ';', which a list would split on.
    set(body "")
    set(rest "${summary}")
    set(header_cells -1)
    set(repaired 0)
    # Collected on the way for the cross-run tables at the top (#799): each
    # run's median %roof per area, and each entry's median time per run. A row
    # is split into cells with its escaped pipes and any ';' set aside as
    # @P@ / @S@, so the cells can live in a CMake list; the tables put them
    # back. An entry's key is area | op | type | shape, as an MD5 so it can
    # name a variable.
    set(run_labels "")        # "native 1T", ... in the session's order
    set(run_idx -1)
    set(table_kind "")        # areas, entries, or "" outside those tables
    set(area_order "")
    set(entry_order "")
    set(in_details OFF)
    while(NOT rest STREQUAL "")
        string(FIND "${rest}" "\n" nl)
        if(nl EQUAL -1)
            set(line "${rest}")
            set(rest "")
        else()
            string(SUBSTRING "${rest}" 0 ${nl} line)
            math(EXPR from "${nl} + 1")
            string(SUBSTRING "${rest}" ${from} -1 rest)
        endif()
        string(REGEX REPLACE "\r$" "" line "${line}")
        if(line MATCHES "^# " OR line MATCHES "^Class `")
            continue()
        endif()
        if(line MATCHES "^\\|")
            string(REPLACE "\\|" "" bare "${line}")
            string(REGEX MATCHALL "[|]" pipes "${bare}")
            list(LENGTH pipes cells)
            if(header_cells EQUAL -1)
                set(header_cells ${cells})
            elseif(NOT cells EQUAL header_cells)
                # The one known source: an integer shape such as "|v| <= 15".
                string(REGEX REPLACE " [|]([A-Za-z0-9_]+)[|] " " \\\\|\\1\\\\| " fixed "${line}")
                string(REPLACE "\\|" "" bare "${fixed}")
                string(REGEX MATCHALL "[|]" pipes "${bare}")
                list(LENGTH pipes cells)
                if(NOT cells EQUAL header_cells)
                    fail("summary.md has a table row with ${cells} cells under a ${header_cells}-cell header "
                         "that this script cannot repair:\n  ${line}")
                endif()
                set(line "${fixed}")
                math(EXPR repaired "${repaired} + 1")
            endif()
        else()
            set(header_cells -1)
        endif()

        # -- for the cross-run tables, and the per-run entry table folded away
        if(line MATCHES "^## .* -- ([^,]+), ([0-9]+) threads?, class ")
            list(APPEND run_labels "${CMAKE_MATCH_1} ${CMAKE_MATCH_2}T")
            math(EXPR run_idx "${run_idx} + 1")
        endif()
        if(line MATCHES "^\\|")
            if(line MATCHES "^\\| area \\| entries \\|")
                set(table_kind areas)
            elseif(line MATCHES "^\\| area \\| op \\|")
                set(table_kind entries)
                string(APPEND body "<details>\n<summary>Every entry of this run</summary>\n\n")
                set(in_details ON)
            elseif(NOT line MATCHES "^\\|[-:|]+\\|$" AND NOT table_kind STREQUAL "" AND run_idx GREATER -1)
                string(REPLACE "\\|" "@P@" r "${line}")
                string(REPLACE ";" "@S@" r "${r}")
                string(REGEX REPLACE "^\\| *" "" r "${r}")
                string(REGEX REPLACE " *\\|$" "" r "${r}")
                string(REGEX REPLACE " *\\| *" ";" cells "${r}")
                list(GET cells 0 c_area)
                if(table_kind STREQUAL "areas")
                    list(GET cells 2 c_med)
                    if(NOT DEFINED "AREA_SEEN_${c_area}")
                        set("AREA_SEEN_${c_area}" ON)
                        list(APPEND area_order "${c_area}")
                    endif()
                    set("AREA_${c_area}_${run_idx}" "${c_med}")
                else()
                    list(GET cells 1 c_op)
                    list(GET cells 2 c_type)
                    list(GET cells 3 c_shape)
                    list(GET cells 4 c_time)
                    string(MD5 id "${c_area}|${c_op}|${c_type}|${c_shape}")
                    if(NOT DEFINED "ENTRY_${id}")
                        set("ENTRY_${id}" "| ${c_area} | ${c_op} | ${c_type} | ${c_shape} |")
                        list(APPEND entry_order "${id}")
                    endif()
                    if(DEFINED "ENTRY_${id}_${run_idx}")
                        fail("summary.md lists the entry ${c_area} ${c_op} ${c_type} ${c_shape} twice in one run")
                    endif()
                    set("ENTRY_${id}_${run_idx}" "${c_time}")
                endif()
            endif()
        else()
            set(table_kind "")
            if(in_details)
                string(APPEND body "\n</details>\n")
                set(in_details OFF)
            endif()
        endif()
        string(APPEND body "${line}\n")
    endwhile()
    if(in_details)
        string(APPEND body "\n</details>\n")
    endif()

    # -- the cross-run tables -----------------------------------------------------
    set(across "")
    list(LENGTH run_labels n_runs)
    if(n_runs GREATER 1)
        set(run_head "|")
        set(rule "|")
        foreach(lbl IN LISTS run_labels)
            string(APPEND run_head " ${lbl} |")
            string(APPEND rule "---:|")
        endforeach()
        math(EXPR last_run "${n_runs} - 1")
        string(APPEND across
            "## Across the runs\n\n"
            "Each column is one run of this session: the build variant and its thread count "
            "(1T is one thread). The runs follow below, each with its full entry table.\n\n"
            "### Median %roof by area\n\n"
            "| area ${run_head}\n|---${rule}\n")
        foreach(a IN LISTS area_order)
            set(row "| ${a} |")
            foreach(i RANGE ${last_run})
                if(DEFINED "AREA_${a}_${i}")
                    string(APPEND row " ${AREA_${a}_${i}} |")
                else()
                    string(APPEND row " -- |")
                endif()
            endforeach()
            string(APPEND across "${row}\n")
        endforeach()
        list(LENGTH entry_order n_entries)
        string(APPEND across
            "\n### Every entry: median time\n\n"
            "The median time of each of the ${n_entries} entries in each run. The fastest run "
            "of each entry is in bold; -- is an entry the run did not measure.\n\n"
            "| area | op | type | shape ${run_head}\n|---|---|---|---${rule}\n")
        foreach(id IN LISTS entry_order)
            # The fastest: times are fixed-point "<n>.<3 digits> ms", so without
            # the point they compare as integers (microseconds).
            set(best "")
            foreach(i RANGE ${last_run})
                if(DEFINED "ENTRY_${id}_${i}" AND "${ENTRY_${id}_${i}}" MATCHES "^([0-9]+)[.]([0-9][0-9][0-9]) ms$")
                    math(EXPR us "${CMAKE_MATCH_1} * 1000 + 1${CMAKE_MATCH_2} - 1000")
                    set("US_${i}" ${us})
                    if(best STREQUAL "" OR us LESS best)
                        set(best ${us})
                    endif()
                else()
                    unset("US_${i}")
                endif()
            endforeach()
            set(row "${ENTRY_${id}}")
            foreach(i RANGE ${last_run})
                if(NOT DEFINED "ENTRY_${id}_${i}")
                    string(APPEND row " -- |")
                elseif(DEFINED "US_${i}" AND "${US_${i}}" EQUAL "${best}")
                    string(APPEND row " **${ENTRY_${id}_${i}}** |")
                else()
                    string(APPEND row " ${ENTRY_${id}_${i}} |")
                endif()
            endforeach()
            string(APPEND across "${row}\n")
        endforeach()
        string(APPEND across "\n")
        string(REPLACE "@P@" "\\|" across "${across}")
        string(REPLACE "@S@" ";" across "${across}")
    endif()
    string(REGEX REPLACE "^\n+" "" body "${body}")
    if(repaired GREATER 0)
        note("repaired ${repaired} table rows with unescaped '|' (cards from an mtl5_bench before #758)")
    endif()

    string(SUBSTRING "${commit}" 0 12 commit_short)
    set(commit_cell "`${commit_short}`")
    if(dirty)
        string(APPEND commit_cell " (**dirty tree** -- not reproducible from this commit)")
    endif()
    set(failed_cell "${total_failed}")
    if(total_failed GREATER 0)
        set(failed_cell "**${total_failed}** -- see the **FAIL** rows below")
    endif()
    if(cpus STREQUAL "")
        set(cpus "not recorded")
    endif()
    if(governor STREQUAL "")
        set(governor "not recorded")
    endif()
    # Pinned sessions (#737) name the CPUs and the policy; older ones fall back
    # to the affinity count and the governor preflight recorded.
    # Pinned sessions (#737) name the CPUs and the policy. Older sidecars record
    # neither, which is not the same as "not applied": say so.
    if(pin_kind STREQUAL "pinned")
        set(cpus_cell "`${bench_cpus}` (pinned)")
    elseif(pin_kind STREQUAL "unpinned")
        set(cpus_cell "${cpus} available, not pinned")
    else()
        set(cpus_cell "${cpus} available, pinning not recorded")
    endif()
    if(clock_policy STREQUAL "<not recorded>")
        set(clock_cell "not recorded (governor `${governor}`)")
    else()
        set(clock_cell "${clock_policy} (governor `${governor}`)")
    endif()
    # Free text in a table cell: a | would open a new column.
    string(REPLACE "|" "\\|" clock_cell "${clock_cell}")
    set(earlier "")
    foreach(s IN LISTS sessions)
        if(NOT s STREQUAL SESSION)
            string(APPEND earlier "`${s}`, ")
        endif()
    endforeach()
    string(REGEX REPLACE ", $" "" earlier "${earlier}")
    if(earlier STREQUAL "")
        set(earlier "none")
    endif()

    if(class STREQUAL "medium")
        set(page "# mtl5_bench capability card -- ${MACHINE}\n\n")
    else()
        set(page "# mtl5_bench capability card -- ${MACHINE}, class ${class}\n\n")
    endif()
    string(APPEND page
        "<!-- Generated by benchmarks/publish_platform.cmake from ${DATA_REL}/.\n"
        "     Do not edit by hand: publish a new session instead (benchmarks/README.md). -->\n\n"
        "The platform benchmark's capability cards for the `${MACHINE}` machine described on the\n"
        "[benchmark systems](../systems.md) page: every operation family, measured against this\n"
        "machine's FMA peak and memory bandwidth (#721). This page shows the latest published\n"
        "`${class}` session; every session's raw results stay in the data directory.\n\n")
    if(NOT class STREQUAL "medium")
        string(APPEND page
            "The standard card is the `medium` class, [${MACHINE}](${MACHINE}.md). This page is the\n"
            "`${class}` class: larger problems, past more of the cache hierarchy.\n\n")
    endif()
    if(PRELIMINARY)
        string(APPEND page
            "> **Preliminary.** Measured outside #737's methodology: cores not pinned, the machine's\n"
            "> clock policy not applied, one session, so no repeatability band.")
        if(DEFINED NOTE AND NOT NOTE STREQUAL "")
            string(APPEND page " ${NOTE}")
        endif()
        string(APPEND page "\n\n")
    elseif(DEFINED NOTE AND NOT NOTE STREQUAL "")
        string(APPEND page "${NOTE}\n\n")
    endif()
    string(APPEND page
        "| | |\n|---|---|\n"
        "| session | `${SESSION}` (UTC) |\n"
        "| commit | ${commit_cell} |\n"
        "| class | `${class}` |\n"
        "| runs | ${runs} |\n"
        "| failed checks | ${failed_cell} |\n"
        "| CPUs | ${cpus_cell} |\n"
        "| clock policy | ${clock_cell} |\n"
        "| raw data | [`${DATA_REL}/`](https://github.com/stillwater-sc/mtl5/tree/main/${DATA_REL}) |\n"
        "| earlier sessions | ${earlier} |\n\n"
        "${across}"
        "${body}")

    if(DRY_RUN)
        note("would write ${PAGE_REL}")
    else()
        file(WRITE "${PAGE}" "${page}")
        note("wrote ${PAGE_REL}")
    endif()
endif()

# -- 4. register the page on the site ----------------------------------------------
set(SYNC "${REPO}/docs-site/sync-content.mjs")
file(READ "${SYNC}" sync)
set(key "'benchmarks/cards/${CARD}.md'")
string(FIND "${sync}" "${key}" have)
if(have EQUAL -1)
    set(anchor "  // benchmarks/publish_platform.cmake (which also adds the entry here).\n")
    string(FIND "${sync}" "${anchor}" at)
    if(at EQUAL -1)
        fail("cannot find the mtl5_bench card block in docs-site/sync-content.mjs to add ${key}")
    endif()
    set(entry "  ${key}:")
    string(LENGTH "${entry}" len)
    while(len LESS 48)
        string(APPEND entry " ")
        math(EXPR len "${len} + 1")
    endwhile()
    string(APPEND entry "${key},\n")
    string(LENGTH "${anchor}" alen)
    math(EXPR insert_at "${at} + ${alen}")
    string(SUBSTRING "${sync}" 0 ${insert_at} head)
    string(SUBSTRING "${sync}" ${insert_at} -1 tail)
    if(DRY_RUN)
        note("would add ${key} to docs-site/sync-content.mjs")
    else()
        file(WRITE "${SYNC}" "${head}${entry}${tail}")
        note("added ${key} to docs-site/sync-content.mjs")
    endif()
endif()

# -- 5. link the page from the Systems table -------------------------------------
# The machine's row is the line that starts "| `<machine>` |"; its LAST cell is
# the "mtl5_bench card" column, which this script owns. It is set to
# "[Card](cards/<machine>.md)", plus " (preliminary)" when the page is,
# so it follows the page: only when the page was rewritten (latest session).
set(changed_files "docs-site/sync-content.mjs")
set(card_column "| mtl5_bench card |")
string(FIND "${systems_text}" "${card_column}" have_column)
string(FIND "${systems_lower}" "\n| `${MACHINE}` |" row_at)
if(have_column EQUAL -1 OR row_at EQUAL -1)
    string(FIND "${systems_text}" "(cards/${MACHINE}.md)" linked)
    if(linked EQUAL -1)
        message(WARNING "publish_platform: docs/benchmarks/systems.md has no Systems-table row "
                        "\"| `${MACHINE}` |\" with an \"mtl5_bench card\" column -- add a "
                        "[Card](cards/${MACHINE}.md) cell to its row by hand")
    endif()
elseif(SESSION STREQUAL latest)
    math(EXPR row_at "${row_at} + 1")
    string(SUBSTRING "${systems_text}" ${row_at} -1 rest)
    string(FIND "${rest}" "\n" row_len)
    if(row_len EQUAL -1)
        string(LENGTH "${rest}" row_len)
    endif()
    string(SUBSTRING "${rest}" 0 ${row_len} row)
    string(SUBSTRING "${rest}" ${row_len} -1 after)
    string(SUBSTRING "${systems_text}" 0 ${row_at} before)
    # Trailing blanks stay out of the cell arithmetic. (No CR to handle:
    # file(READ) drops them, and the files are written with LF.) Strip with a
    # regex that cannot match an empty string: CMake before 4.x fails on one
    # that does, as "[ \t]*$" did on every row without trailing blanks.
    string(REGEX REPLACE "[ \t]+$" "" row_trim "${row}")
    string(LENGTH "${row_trim}" n)
    string(SUBSTRING "${row}" ${n} -1 row_end)
    set(row "${row_trim}")
    if(NOT row MATCHES "\\|$")
        fail("the systems.md row for ${MACHINE} does not end in '|': ${row}")
    endif()
    math(EXPR n "${n} - 1")
    string(SUBSTRING "${row}" 0 ${n} row_open)
    string(FIND "${row_open}" "|" last_bar REVERSE)
    math(EXPR last_bar "${last_bar} + 1")
    string(SUBSTRING "${row_open}" 0 ${last_bar} row_head)
    # The cell: the medium card, then a link per other class whose page exists,
    # " · [large](cards/<MACHINE>-large.md)", each with " (preliminary)" as its
    # page is (#885). Publishing one class rewrites its own part and keeps the
    # others' links as they were.
    string(SUBSTRING "${row_open}" ${last_bar} -1 old_cell)
    string(STRIP "${old_cell}" old_cell)
    set(suffix_re " · \\[[a-z]+\\]\\(cards/${MACHINE}-[a-z]+\\.md\\)( \\(preliminary\\))?")
    if(class STREQUAL "medium")
        set(cell "[Card](cards/${MACHINE}.md)")
        if(PRELIMINARY)
            string(APPEND cell " (preliminary)")
        endif()
        string(REGEX MATCHALL "${suffix_re}" kept "${old_cell}")
        foreach(k IN LISTS kept)
            string(APPEND cell "${k}")
        endforeach()
    else()
        set(own_re " · \\[${class}\\]\\(cards/${MACHINE}-${class}\\.md\\)( \\(preliminary\\))?")
        string(REGEX REPLACE "${own_re}" "" cell "${old_cell}")
        if(cell STREQUAL "" OR cell STREQUAL "—")
            set(cell "—")
        endif()
        string(APPEND cell " · [${class}](cards/${CARD}.md)")
        if(PRELIMINARY)
            string(APPEND cell " (preliminary)")
        endif()
    endif()
    set(new_row "${row_head} ${cell} |")
    if(new_row STREQUAL row)
        note("docs/benchmarks/systems.md already links the page")
    elseif(DRY_RUN)
        note("would set the systems.md card cell for ${MACHINE} to: ${cell}")
    else()
        file(WRITE "${SYSTEMS_MD}" "${before}${new_row}${row_end}${after}")
        note("set the systems.md card cell for ${MACHINE} to: ${cell}")
        string(APPEND changed_files " docs/benchmarks/systems.md")
    endif()
endif()

if(NOT DRY_RUN)
    message(STATUS "publish_platform: done. Review, then commit:\n"
                   "  git add ${DATA_REL} ${PAGE_REL} ${changed_files}")
endif()
