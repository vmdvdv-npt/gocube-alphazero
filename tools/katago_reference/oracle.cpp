#include "game/board.h"
#include "game/boardhistory.h"
#include "game/rules.h"
#include "external/nlohmann_json/json.hpp"

#include <algorithm>
#include <array>
#include <deque>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using nlohmann::json;

#ifdef DAOQI_TORUS_REFERENCE
static constexpr const char* PINNED_COMMIT = "38e31dd05177a3fc6668c006eca74a4c9e983811";
static constexpr const char* REFEREE_PROTOCOL = "daoqi-torus9-score-trace-v1";
static constexpr const char* BOARD_SCORE_PROTOCOL = "daoqi-torus9-score-board-v1";
#else
static constexpr const char* PINNED_COMMIT = "f6bc4b19a1686caa2d088b56251e8c11c8be6d51";
static constexpr float KOMI = 0.5f;
static const Rules RULES(Rules::KO_SIMPLE, Rules::SCORING_TERRITORY, Rules::TAX_SEKI,
                         false, false, Rules::WHB_ZERO, false, KOMI);
#endif

struct OracleGame {
  int xSize = 0;
  int ySize = 0;
  Board board;
  BoardHistory history;
  Player nextPlayer = P_BLACK;

  OracleGame(int x, int y, float komi, bool japanese = false)
    : xSize(x), ySize(y), board(x, y),
#ifdef DAOQI_TORUS_REFERENCE
      history(board, P_BLACK, Rules(japanese ? Rules::KO_SIMPLE : Rules::KO_POSITIONAL,
                                     japanese ? Rules::SCORING_TERRITORY : Rules::SCORING_AREA,
                                     japanese ? Rules::TAX_SEKI : Rules::TAX_NONE,
                                     false, false, Rules::WHB_ZERO, false, komi), 0) {
    if(x != y || (x != 9 && x != 16))
      throw std::runtime_error("Daoqi rule oracle requires 9x9 or 16x16");
    if(komi != 0.5f && komi != 1.5f && komi != 2.5f && komi != 3.5f && komi != 4.5f)
      throw std::runtime_error("Unsupported Daoqi komi");
#else
      history(board, P_BLACK, RULES, 0, BoardHistoryModes()) {
    if(komi != KOMI)
      throw std::runtime_error("Wrong komi for pinned rule oracle");
#endif
  }

  Loc point(int x, int y) const {
    if(x < 0 || x >= xSize || y < 0 || y >= ySize)
      throw std::runtime_error("point is outside board");
    return Location::getLoc(x, y, xSize);
  }

  json pointJson(Loc loc) const {
    if(loc == Board::NULL_LOC || loc == Board::PASS_LOC)
      return nullptr;
    return json::array({Location::getX(loc, xSize), Location::getY(loc, xSize)});
  }

  void resetPosition(const json& setup) {
    this->board = Board(xSize, ySize);
    if(setup.contains("black"))
      for(const auto& p : setup.at("black"))
        this->board.setStone(point(p.at(0), p.at(1)), C_BLACK);
    if(setup.contains("white"))
      for(const auto& p : setup.at("white"))
        this->board.setStone(point(p.at(0), p.at(1)), C_WHITE);
    // The protocol names capture counts by captured colour, matching
    // KataGo's Board fields.  This is distinct from GoCube's public state,
    // which stores counts by capturing player.
    if(setup.contains("captures")) {
      const auto& captures = setup.at("captures");
      this->board.numBlackCaptures = captures.value("black", 0);
      this->board.numWhiteCaptures = captures.value("white", 0);
    }
    std::string player = setup.value("next_player", "B");
    nextPlayer = (player == "W" || player == "white") ? P_WHITE : P_BLACK;
    int encorePhase = setup.value("encore_phase", 0);
    history.clear(board, nextPlayer, history.rules, encorePhase);
    if(setup.contains("second_cleanup_start_colors")) {
      const auto& colors = setup.at("second_cleanup_start_colors");
      if(!colors.is_array() || colors.size() != static_cast<size_t>(xSize * ySize))
        throw std::runtime_error("second_cleanup_start_colors must contain one value per point");
      for(int y = 0; y < ySize; y++)
        for(int x = 0; x < xSize; x++)
          history.secondEncoreStartColors[point(x, y)] = colors.at(y * xSize + x).get<int>();
    }
  }

  json snapshot() const {
    json result;
    Color area[Board::MAX_ARR_SIZE];
    bool nonPassAliveStones = false;
    bool safeBigTerritories = false;
    bool unsafeBigTerritories = false;
    board.calculateArea(
      area,
      nonPassAliveStones,
      safeBigTerritories,
      unsafeBigTerritories,
      false
    );
    bool allPointsPassAlive = true;
    for(int y = 0; y < ySize && allPointsPassAlive; y++)
      for(int x = 0; x < xSize; x++)
        if(area[point(x, y)] == C_EMPTY) {
          allPointsPassAlive = false;
          break;
        }
    result["ok"] = true;
    result["katago_commit"] = PINNED_COMMIT;
    result["board"] = json::array();
    for(int y = 0; y < ySize; y++)
      for(int x = 0; x < xSize; x++)
        result["board"].push_back((int)board.colors[point(x, y)]);
    result["next_player"] = nextPlayer == P_BLACK ? "B" : "W";
    result["legal_mask"] = json::array();
    for(int y = 0; y < ySize; y++)
      for(int x = 0; x < xSize; x++)
        result["legal_mask"].push_back(
          (!history.isGameFinished && !history.isNoResult && history.isLegal(board, point(x, y), nextPlayer)) ? 1 : 0
        );
    result["legal_mask"].push_back(
      (!history.isGameFinished && !history.isNoResult && history.isLegal(board, Board::PASS_LOC, nextPlayer)) ? 1 : 0
    );

    if(history.isNoResult)
      result["phase"] = "NO_RESULT";
    else if(history.isGameFinished)
      result["phase"] = "SCORED";
    else if(history.encorePhase == 0)
      result["phase"] = "MAIN";
    else if(history.encorePhase == 1)
      result["phase"] = "CLEANUP_1";
    else
      result["phase"] = "CLEANUP_2";

    result["simple_ko"] = pointJson(board.ko_loc);
    result["ko_recap_blocked"] = json::array();
    for(int y = 0; y < ySize; y++)
      for(int x = 0; x < xSize; x++)
        if(history.koRecapBlocked[point(x, y)])
          result["ko_recap_blocked"].push_back(json::array({x, y}));
    result["is_game_finished"] = history.isGameFinished;
    result["is_no_result"] = history.isNoResult;
    if(history.winner == P_BLACK)
      result["winner"] = "black";
    else if(history.winner == P_WHITE)
      result["winner"] = "white";
    else if(history.isGameFinished)
      result["winner"] = "draw";
    else
      result["winner"] = nullptr;
    result["final_score"] = history.isScored
      ? json(history.finalWhiteMinusBlackScore) : json(nullptr);
    result["captures"] = {
      {"black", board.numBlackCaptures},
      {"white", board.numWhiteCaptures}
    };
    result["all_points_pass_alive"] = allPointsPassAlive;
    result["encore_phase"] = history.encorePhase;
#ifdef DAOQI_TORUS_REFERENCE
    result["move_count"] = history.moveHistory.size();
    result["consecutive_passes"] = history.consecutiveEndingPasses;
#endif
    Color formalArea[Board::MAX_ARR_SIZE];
    history.getAreaNow(board, formalArea);
    result["formal_area"] = json::array();
    for(int y = 0; y < ySize; y++)
      for(int x = 0; x < xSize; x++)
        result["formal_area"].push_back((int)formalArea[point(x, y)]);
    result["white_bonus_score"] = history.whiteBonusScore;
    result["second_cleanup_start_colors"] = json::array();
    for(int y = 0; y < ySize; y++)
      for(int x = 0; x < xSize; x++)
        result["second_cleanup_start_colors"].push_back(
          (int)history.secondEncoreStartColors[point(x, y)]
        );
    return result;
  }

#ifdef DAOQI_TORUS_REFERENCE
  json scoreBoard(const json& colors) {
    if(!colors.is_array() || colors.size() != xSize*ySize)
      throw std::runtime_error("Expected all terminal board colors");
    auto stones = colors.get<std::vector<int>>();
    // Install each chain starting at a permanent liberty. This keeps every
    // partial chain live while using the pinned engine's normal board API.
    std::vector<bool> seen(xSize*ySize, false);
    auto neighbors = [this](int i) {
      int x = i % xSize, y = i / xSize;
      return std::array<int,4>{y*xSize+(x+xSize-1)%xSize, y*xSize+(x+1)%xSize, ((y+xSize-1)%xSize)*xSize+x, ((y+1)%xSize)*xSize+x};
    };
    for(int i = 0; i < xSize*ySize; i++)
      if(!colors.at(i).is_number_integer() || stones[i] < 0 || stones[i] > 2)
        throw std::runtime_error("Invalid terminal board color");
    for(Color color : {C_BLACK, C_WHITE}) {
      std::vector<int> queue;
      for(int i = 0; i < xSize*ySize; i++)
        if(stones[i] == color)
          for(int adj : neighbors(i))
            if(stones[adj] == C_EMPTY) {
              seen[i] = true;
              queue.push_back(i);
              break;
            }
      for(size_t cursor = 0; cursor < queue.size(); cursor++) {
        int i = queue[cursor];
        board.setStone(point(i % xSize, i / xSize), color);
        for(int adj : neighbors(i))
          if(stones[adj] == color && !seen[adj]) {
            seen[adj] = true;
            queue.push_back(adj);
          }
      }
    }
    for(int i = 0; i < xSize*ySize; i++)
      if(board.colors[point(i % xSize, i / xSize)] != stones[i])
        throw std::runtime_error("Terminal board contains a chain without liberties");
    Color area[Board::MAX_ARR_SIZE];
    history.clear(board, P_BLACK, history.rules, 0);
    history.endAndScoreGameNow(board, area);
    json formalArea = json::array();
    for(int i = 0; i < xSize*ySize; i++)
      formalArea.push_back((int)area[point(i % xSize, i / xSize)]);
    return {{"ok", true}, {"protocol", xSize == 9 ? BOARD_SCORE_PROTOCOL : "daoqi-torus16-score-board-v1"}, {"katago_commit", PINNED_COMMIT},
            {"rules", history.rules.toJson()}, {"board", colors}, {"formal_area", formalArea},
            {"final_score", history.finalWhiteMinusBlackScore},
            {"winner", history.winner == P_BLACK ? "black" : history.winner == P_WHITE ? "white" : "draw"}};
  }

  void replay(const json& actions, size_t begin = 0) {
    if(!actions.is_array())
      throw std::runtime_error("Trace must be an array of point indices or PASS");
    for(size_t i = begin; i < actions.size(); i++) {
      const auto& action = actions[i];
      if(history.isGameFinished || history.isNoResult)
        throw std::runtime_error("Trace continues after terminal");
      Loc loc;
      if(action == "PASS")
        loc = Board::PASS_LOC;
      else if(action.is_number_integer() && action >= 0 && action < xSize*ySize) {
        int index = action.get<int>();
        loc = point(index % xSize, index / xSize);
      }
      else
        throw std::runtime_error("Invalid trace action");
      if(!history.isLegal(board, loc, nextPlayer))
        throw std::runtime_error("Illegal trace move at ply " + std::to_string(history.moveHistory.size() + 1));
      history.makeBoardMoveAssumeLegal(board, loc, nextPlayer, nullptr);
      nextPlayer = getOpp(nextPlayer);
    }
  }

  // A board alone loses pass-for-ko, captures and encore history. Search
  // and final verification both use strict BoardHistory legality from ply 1.
  json ruleState(const json& actions) {
    replay(actions);
    json result = snapshot();
    result["protocol"] = "daoqi-torus9-rule-state-v1";
    result["rules"] = history.rules.toJson();
    return result;
  }

  json scoreTrace(const json& actions) {
    replay(actions);
    if(!history.isGameFinished || !history.isScored || history.isNoResult ||
       history.consecutiveEndingPasses != 2)
      throw std::runtime_error("Trace did not finish with two passes");
    json result = snapshot();
    result["protocol"] = xSize == 9 ? REFEREE_PROTOCOL : "daoqi-torus16-score-trace-v1";
    result["rules"] = history.rules.toJson();
    return result;
  }
#endif

  json play(const json& move) {
    Loc loc = Board::PASS_LOC;
    if(move.is_array())
      loc = point(move.at(0), move.at(1));
    else if(move.is_string() && move.get<std::string>() != "pass")
      throw std::runtime_error("move must be [x,y] or pass");

    if(!history.isLegal(board, loc, nextPlayer))
      return {{"ok", false}, {"error", "illegal"}, {"snapshot", snapshot()}};
    Player played = nextPlayer;
    history.makeBoardMoveAssumeLegal(board, loc, played, nullptr);
    nextPlayer = getOpp(played);
    return snapshot();
  }
};

#ifdef DAOQI_TORUS_REFERENCE
// Search revisits nearby histories across several interleaved games. Cache
// exact, legal eight-ply prefixes, including all BoardHistory ko/encore state.
// The independent rule_state path always adjudicates from the empty board.
static json searchStep(const json& actions, bool japanese) {
  struct Prefix {
    bool japanese;
    json actions;
    OracleGame position;
  };
  static std::deque<Prefix> cache;
  if(!actions.is_array())
    throw std::runtime_error("Expected an action array");
  // JSON numeric equality accepts floats equal to integers. Reject them
  // even when the corresponding integral trace was cached earlier.
  for(const auto& action : actions)
    if(!action.is_number_integer() && action != "PASS")
      throw std::runtime_error("Invalid trace action");
  const size_t length = actions.size() / 8 * 8;
  const Prefix* hit = nullptr;
  for(const auto& entry : cache) {
    if(entry.japanese == japanese && entry.actions.size() == length &&
       std::equal(entry.actions.begin(), entry.actions.end(), actions.begin())) {
      hit = &entry;
      break;
    }
  }
  if(!hit) {
    json prefix(actions.begin(), actions.begin() + length);
    OracleGame base(9, 9, 1.5f, japanese);
    base.replay(prefix);
    cache.push_front({japanese, std::move(prefix), std::move(base)});
    if(cache.size() > 32)
      cache.pop_back();
    hit = &cache.front();
  }
  OracleGame node(hit->position);
  node.replay(actions, length);
  const auto& history = node.history;
  if(history.isGameFinished)
    return node.ruleState(json::array());

  // Avoid two area calculations and three large JSON arrays per leaf.
  std::string board, legal, start;
  json blocked = json::array();
  for(int i = 0; i < 81; i++) {
    Loc loc = node.point(i % 9, i / 9);
    board += char('0' + node.board.colors[loc]);
    legal += history.isLegal(node.board, loc, node.nextPlayer) ? '1' : '0';
    start += char('0' + history.secondEncoreStartColors[loc]);
    if(history.koRecapBlocked[loc])
      blocked.push_back(json::array({i % 9, i / 9}));
  }
  legal += history.isLegal(node.board, Board::PASS_LOC, node.nextPlayer) ? '1' : '0';
  return {{"ok", true}, {"katago_commit", PINNED_COMMIT}, {"protocol", "daoqi-torus9-rule-state-v1"},
          {"rules", history.rules.toJson()}, {"move_count", history.moveHistory.size()},
          {"next_player", node.nextPlayer == P_BLACK ? "B" : "W"},
          {"board", board}, {"legal_mask", legal}, {"second_cleanup_start_colors", start},
          {"ko_recap_blocked", blocked}, {"white_bonus_score", history.whiteBonusScore},
          {"encore_phase", history.encorePhase}, {"consecutive_passes", history.consecutiveEndingPasses},
          {"is_game_finished", false}, {"is_no_result", history.isNoResult}, {"final_score", nullptr}};
}
#endif

int main() {
  try {
    Board::initHash();
    std::string line;
    std::unique_ptr<OracleGame> game;
    while(std::getline(std::cin, line)) {
      if(line.empty())
        continue;
      try {
        json command = json::parse(line);
        std::string op = command.at("op").get<std::string>();
        if(op == "new") {
          int x = command.at("x_size").get<int>();
          int y = command.at("y_size").get<int>();
          float komi = command.at("komi").get<float>();
          game = std::make_unique<OracleGame>(x, y, komi);
          std::cout << game->snapshot().dump() << std::endl;
#ifdef DAOQI_TORUS_REFERENCE
        } else if(op == "rule_state" || op == "rule_step") {
          const auto& profile = command.at("profile");
          if(profile != "japanese" && profile != "chinese")
            throw std::runtime_error("Unknown Torus9 rules profile");
          if(op == "rule_step") {
            std::cout << searchStep(command.at("actions"), profile == "japanese").dump() << std::endl;
            continue;
          }
          OracleGame position(9, 9, 1.5f, profile == "japanese");
          std::cout << position.ruleState(command.at("actions")).dump() << std::endl;
        } else if(op == "score_trace") {
          int size = command.value("size", 9);
          OracleGame scoringGame(size, size, command.at("komi").get<float>());
          std::cout << scoringGame.scoreTrace(command.at("actions")).dump() << std::endl;
        } else if(op == "score_board") {
          int size = command.value("size", 9);
          OracleGame scoringGame(size, size, command.at("komi").get<float>());
          std::cout << scoringGame.scoreBoard(command.at("board")).dump() << std::endl;
#endif
        } else if(op == "setup") {
          if(!game)
            throw std::runtime_error("setup requires new first");
          game->resetPosition(command);
          std::cout << game->snapshot().dump() << std::endl;
        } else if(op == "play") {
          if(!game)
            throw std::runtime_error("play requires new first");
          std::cout << game->play(command.at("move")).dump() << std::endl;
        } else if(op == "snapshot") {
          if(!game)
            throw std::runtime_error("snapshot requires new first");
          std::cout << game->snapshot().dump() << std::endl;
        } else {
          throw std::runtime_error("unknown oracle operation");
        }
      } catch(const std::exception& exc) {
        std::cout << json({
          {"ok", false},
          {"error", exc.what()},
          {"katago_commit", PINNED_COMMIT}
        }).dump() << std::endl;
      }
    }
  } catch(const std::exception& exc) {
    std::cerr << exc.what() << std::endl;
    return 2;
  }
  return 0;
}
