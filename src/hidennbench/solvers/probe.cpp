// C3 regression. Synthetic contact query only, same barrier function and material units as the solver.
extern "C" double test_platen(double x, double z, double *out) {
    double material[19]={7.85e-6,200,.3};
    V point={x,0,z}, velocity={}, force={};
    Shape sheet(1,0,&point,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,material);
    sheet.gauge[0]=1;
    sheet.mass[0]=1;
    sheet.active.push_back(0);
    // Offset plate. half thickness 0.5 mm + half shell gauge 0.5 mm = 1 mm gap.
    Platen plate={{.4,0,0},{1,0,0},{0,0,1},2,2,.5,0};
    double peak=0, energy=0;
    double reaction=barrier(sheet,plate,&point,&velocity,&force,0,0,peak,energy);
    out[0]=force.x;
    out[1]=force.z;
    out[2]=peak;
    out[3]=energy;
    return reaction;
}
