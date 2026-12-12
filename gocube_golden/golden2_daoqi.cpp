// Independent test driver for the pinned Torus fork. No model, custom scorer,
// setup stones, or Arena board-size restrictions. Each line is a whole game.
#include "game/boardhistory.h"
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

static void verify(const std::string& line) {
  std::istringstream in(line);
  int size, count;
  float komi;
  if(!(in >> size >> komi >> count) || size < 3 || size > Board::MAX_LEN || count < 2)
    throw std::runtime_error("invalid trace header");
  Board board(size, size);
  Rules rules(Rules::KO_POSITIONAL, Rules::SCORING_AREA, Rules::TAX_NONE,
              false, false, Rules::WHB_ZERO, false, komi);
  BoardHistory history(board, P_BLACK, rules, 0);
  Player player = P_BLACK;
  auto loc = [size](int p) { return Location::getLoc(p % size, p / size, size); };
  for(int ply = 0; ply < count; ++ply) {
    int p;
    if(!(in >> p) || p < -1 || p >= size * size || history.isGameFinished)
      throw std::runtime_error("invalid trace at ply " + std::to_string(ply + 1));
    Loc move = p == -1 ? Board::PASS_LOC : loc(p);
    if(!history.isLegal(board, move, player))
      throw std::runtime_error("illegal move at ply " + std::to_string(ply + 1));
    history.makeBoardMoveAssumeLegal(board, move, player, nullptr);
    player = getOpp(player);
  }
  std::string extra;
  if(in >> extra || !history.isGameFinished || !history.isScored || history.isNoResult ||
     history.consecutiveEndingPasses != 2)
    throw std::runtime_error("expected scored double pass");

  Color area[Board::MAX_ARR_SIZE], alive[Board::MAX_ARR_SIZE];
  history.getAreaNow(board, area);
  board.calculateArea(alive, false, false, false, false);
  std::cout << std::setprecision(10) << history.finalWhiteMinusBlackScore << ' ' << int(history.winner);
  for(const Color* plane : {board.colors, area, alive}) {
    std::cout << ' ';
    for(int p = 0; p < size * size; ++p)
      std::cout << int(plane[loc(p)]);
  }
  std::cout << std::endl;
}

int main() {
  Board::initHash();
  std::string line;
  while(std::getline(std::cin, line)) {
    try {
      verify(line);
    } catch(const std::exception& e) {
      std::cerr << e.what() << std::endl;
      return 1;
    }
  }
}
