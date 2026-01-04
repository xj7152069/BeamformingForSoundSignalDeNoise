#define ARMA_DONT_USE_WRAPPER
#define ARMA_DONT_USE_BLAS
#define ARMA_DONT_USE_OPENMP
#include <iostream>
#include <stdio.h>
#include <string.h>
#include <fstream>
#include <iomanip>
#include <math.h>
#include <omp.h>
#include "./include/xjc.h"

using namespace std;
using namespace arma;
/* discription.
fcube data3dtx: the INPUT seismic-gather, i.e. data3dtx(ntrace,nline,nt).
int nx: the trace-number of the INPUT gather.
int nt: the trace Time sampling number.
float dt: time-sampling interval, (unit of dt should be second) ,
fmat coordx: coordx(ntrace,nline), X-coordy each trace .
fmat coordy: coordy(ntrace,nline), Y-coordy each trace .
float px0: the minimum ray-parameter of X-dimensionality, (unit is s/m) .
float dpx: the interval of ray-parameter， (unit is s/m) .
iterations_num: Maximum number of iterations of conjugate gradient method;
residual_ratio: Residual of iterations of conjugate gradient method;
factor_L2: Tikhonov regularization;
factor_L1: L1-regularization;
*/
int main(int argc , char *argv[])
{
    CRMD2d obj;
    obj.ReadPar(argv[1]);

    int nx(obj.nx),ny(1),nt(obj.nt),nf(nt),npx(501),npy(1);
    float dt(obj.dt),dx(obj.dx),dy(dx),dpx(0.000005),dpy(0.000005);

    float fmax(obj.fmax),frule(25),factor_L2(0.1), factor_L1(0.0),\
        iterations_num(325), residual_ratio(1e-3),nthread(obj.ncpu);

    float x0(-dx*(nx-1)/2),y0(-dy*(ny-1)/2),\
        px0(-dpx*(npx-1)/2),py0(-dpy*(npy-1)/2);
    
////////////////////////beamforming denoise////////////////////////
    fcube data3dtx(nx,ny,nt);
    dataread3d_bycol_transpose(data3dtx,nt,nx,obj.fileCSorig.c_str());
    data3dtx=data3dtx/data3dtx.max();

    LinerRadon3d lrt3d;
    lrt3d.InitializePar(nx,ny,nt,npx,npy,\
        dpx,dpy,dt,px0,py0,nthread);
    fmat coordx(nx,ny),coordy(nx,ny);
    coordx=lrt3d.GetCoordx(nx,dx,x0);
    coordy=lrt3d.GetCoordy(ny,dy,y0);
    lrt3d.ParUpdate();
    lrt3d.GetBasePlaneWaveFPX();
    lrt3d.GetHessianAll();
    lrt3d.regularization=true;
    lrt3d.digNormL1=factor_L1*nx*ny;
    lrt3d.digNormL2=factor_L2*nx*ny;

    lrt3d.InputOriginalData(data3dtx);
    lrt3d.GetDataTPbyLRT(true,true);
    //lrt3d.GetDataTPbyLSLRT(iterations_num,residual_ratio);
    lrt3d.weightNoiseLevel=0.5;
    lrt3d.weightSparseness=0.3;
    //lrt3d.GetDataTPbyMixftLSLRT(iterations_num,residual_ratio,95);
    lrt3d.GetDataTPbyLSLRT(iterations_num,residual_ratio);

    lrt3d.basePlaneWaveFPX=conj(lrt3d.basePlaneWaveFPX);
    lrt3d.RecoverDataTXbyInvLRT();
    
    datawrite3d_bycol_transpose(lrt3d.dataRealTP,nt,npx,"./result/data.beamforming.dat");
    datawrite3d_bycol_transpose(lrt3d.rebuildTX,nt,nx,"./result/data.recover.dat");
    data3dtx=data3dtx-lrt3d.rebuildTX;
    datawrite3d_bycol_transpose(data3dtx,nt,nx,"./result/data.err.dat");

////////////////////////matching denoise////////////////////////
    fmat swap2d(nt,nx,fill::zeros), orig2d, noise2d;
    noise2d=data3dtx.col(0);
    noise2d=noise2d.st();
    orig2d=dataread(nt,nx,obj.fileCSorig.c_str());
    int dataTimeWinLen=200, filterLen=5, dataSpaceWinLen=5,\
       dataTimeSlide=1, wienerTikhonov=0.2; 
    //parameters for multiple expand, Can incur significant memory and computational costs
    int phaseNumExpand=4, numTimeShiftExpand=0, d_shift=10;  
    fmat matching2d=obj.GetMatchingDataWithModelOneGather(\
        swap2d, orig2d, noise2d,\
        dataTimeWinLen, filterLen, dataSpaceWinLen,\
        dataTimeSlide, wienerTikhonov, phaseNumExpand,\
        numTimeShiftExpand, d_shift);
    fmat denoise2d=orig2d-matching2d;  //Subtract the matched multiples from the original data
    datawrite(denoise2d,"./result/data.denoise.dat");
    datawrite(matching2d,"./result/data.matching.dat");

    return 0;
}



